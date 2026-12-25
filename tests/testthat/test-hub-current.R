hub_response <- function(data, link = NULL) {
  headers <- list("Content-Type" = "application/json")
  headers$Link <- link
  httr2::response(200, headers = headers,
                   body = charToRaw(jsonlite::toJSON(data, auto_unbox = TRUE)))
}

test_that("credit lookup selects only the requested billing account", {
  urls <- character()
  withr::local_envvar(HF_BILL_TO = "billing")
  httr2::local_mocked_responses(function(req) {
    urls <<- c(urls, req$url)
    expect_null(req$body)
    hub_response(list(balanceUsd = 4.5))
  })
  expect_equal(hf_get_credits(token = "fake")$balanceUsd, 4.5)
  hf_get_credits("my-org", token = "fake")
  expect_equal(urls, c("https://huggingface.co/api/settings/billing/credits",
                       "https://huggingface.co/api/organizations/my-org/billing/credits"))
  expect_error(hf_get_credits("bad/path", token = "fake"), "organization")
})

test_that("the router catalogue handles wrapped and bare records without partial matches", {
  model <- list(
    id = "org/name", reasoning = list(mandatory = TRUE, supported_efforts = list("high")),
    architecture = list(input_modalities = list("text", "image")),
    providers = list(
      list(provider = "x", status = "live", throughput = 28, max_completion_tokens = 120L,
           supported_parameters = list("seed"), uptime_last_day_percent = 99.5,
           pricing = list(input_cache_read = 0.025)),
      list(provider = "y", status = "error")
    )
  )
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "/models")) return(hub_response(list(data = list(model))))
    hub_response(model)
  })
  result <- hf_router_models()
  expect_identical(result, hf_router_models("org/name"))
  expect_equal(result$input_modalities[[1]], c("text", "image"))
  expect_equal(result$cache_read_price, c(0.025, NA))
  expect_true(all(is.na(result$input_price)))
  expect_true(result$reasoning[[1]]$mandatory)
  expect_equal(result$max_completion_tokens, c(120L, NA))
  expect_equal(result$supported_parameters, list("seed", NULL))
  expect_equal(result$uptime_last_day_percent, c(99.5, NA))
})

test_that("task discovery takes one lightweight call and ignores deployment tags", {
  requests <- character()
  httr2::local_mocked_responses(function(req) {
    requests <<- c(requests, req$url)
    if (grepl("router", req$url)) return(hub_response(list(data = list())))
    hub_response(list(pipeline_tag = "feature-extraction", tags = list("endpoints_compatible"),
      inferenceProviderMapping = list(x = list(status = "error", task = "feature-extraction"))))
  })
  result <- hf_check_inference("a/b", quiet = TRUE)
  expect_false(result$available)
  expect_equal(result$providers$provider, "x")
  expect_length(requests, 1)
  expect_match(requests, "expand=inferenceProviderMapping")
})

test_that("search filters use Hub field names and preserve repeated parameters", {
  urls <- character()
  httr2::local_mocked_responses(function(req) {
    urls <<- c(urls, utils::URLdecode(req$url))
    hub_response(list(list(id = "a/b", trendingScore = 42L)))
  })
  out <- hf_search_models(task = "fill-mask", language = "en", tags = "onnx",
    trained_dataset = "a/data", gated = FALSE, apps = c("vllm", "ollama"),
    sort = "trending_score", expand = c("author", "trendingScore"), num_parameters = "max:8B")
  expect_equal(out$trendingScore, 42L)
  for (key in c("sort=trendingScore", "gated=false", "apps=ollama", "apps=vllm",
                "filter=dataset:a/data", "filter=en", "filter=onnx", "num_parameters=max:8B",
                "expand=author", "expand=trendingScore", "pipeline_tag=fill-mask")) {
    expect_match(urls[1], key, fixed = TRUE)
  }
  hf_search_datasets(language = "en", task = "translation", benchmark = "test",
                     gated = TRUE, author = "a")
  expect_match(urls[2], "filter=task_categories:translation")
  expect_match(urls[2], "filter=benchmark:test")
  expect_match(urls[2], "filter=language:en")
  hf_search_spaces(models = "a/b", datasets = "c/d", tags = "gradio", sort = "updated")
  expect_match(urls[3], "models=a/b")
  expect_match(urls[3], "sort=lastModified")
  expect_error(hf_search_models(gated = "yes"), "gated")
})

test_that("paper queries use ranked results and nested paper summaries", {
  httr2::local_mocked_responses(function(req) {
    expect_match(req$url, "/api/papers/search[?]q=example")
    hub_response(list(list(paper = list(id = "id", title = "Example"))))
  })
  expect_equal(hf_search_papers("example")$title, "Example")
})

test_that("repository listings encode revisions and subpaths and follow the cursor", {
  requests <- character()
  next_page <- "https://huggingface.co/api/models/a/b/tree/main?cursor=1,2"
  httr2::local_mocked_responses(function(req) {
    requests <<- c(requests, req$url)
    if (length(requests) == 1L) {
      return(hub_response(list(list(path = "a")), paste0("<", next_page, '>; rel="next"')))
    }
    hub_response(list(list(path = "b"), list(path = "c")))
  })
  out <- hf_list_repo_files("a/b", revision = "refs/pr/1", path = "data/x#y", limit = 2L)
  expect_equal(out$path, c("a", "b"))
  expect_match(requests[1], "refs%2Fpr%2F1/data/x%23y", fixed = TRUE)
  expect_identical(requests[2], next_page)
  expect_equal(hf_file_path("test/file?x.csv"), "test/file%3Fx.csv")
})

test_that("pagination cannot forward a token off the Hub", {
  httr2::local_mocked_responses(function(req) {
    hub_response(list(list(id = "a/b")), '<https://example.org/>; rel="next"')
  })
  expect_error(hf_search_models(token = "fake"), "pagination link")
})

test_that("dataset metadata and column projection work without downloading a split", {
  httr2::local_mocked_responses(function(req) {
    response <- switch(httr2::url_parse(req$url)$path,
      "/splits" = list(splits = list(list(config = "main", split = "test"))),
      "/parquet" = list(parquet_files = list(list(filename = "a.parquet")), partial = TRUE),
      "/size" = list(size = list(dataset = list(num_rows = 5))),
      "/api/datasets/a/b/croissant" = list(name = "b"),
      "/rows" = list(rows = list(list(row = list(a = 1, b = 2, c = 3))))
    )
    hub_response(response)
  })
  expect_equal(hf_dataset_splits("a/b")$split, "test")
  expect_true(attr(hf_dataset_parquet("a/b"), "partial"))
  expect_equal(hf_dataset_size("a/b")$size$dataset$num_rows, 5)
  expect_equal(hf_dataset_croissant("a/b")$name, "b")
  x <- hf_load_dataset("a/b", config = "main", columns = c("c", "a"))
  expect_named(x, c("c", "a", ".dataset", ".split"))
  expect_error(hf_load_dataset("a/b", config = "main", columns = "y"), "Unknown")
})
