endpoint_response <- function(json, status = 200L) {
  httr2::response(status, headers = list("Content-Type" = "application/json"),
                  body = charToRaw(json))
}

endpoint_json <- function(state = "running", created = "2026-12-01") {
  sprintf(paste0(
    '{"name":"demo","type":"private","model":{"repository":"org/model","task":"audio-classification"},',
    '"compute":{"instanceType":"intel-spr","instanceSize":"x4","geoRegion":"us",',
    '"scaling":{"minReplica":0,"maxReplica":1,"scaleToZeroTimeout":15}},',
    '"status":{"state":"%s","createdAt":"%s","url":"https://example.invalid","readyReplica":1}}'
  ), state, created)
}

endpoint_catalog <- function() {
  endpoint_response(paste0(
    '{"computes":[{"accelerator":"cpu","instanceType":"intel-spr","instanceSize":"x4",',
    '"pricePerHour":0.134,"memoryGb":8,"geoRegions":[',
    '{"geoRegionName":"us","computeStatus":"available"},',
    '{"geoRegionName":"eu","computeStatus":"not_available"}]}]}'
  ))
}

test_that("endpoint mutations require explicit confirmation before any requests", {
  httr2::local_mocked_responses(function(req) stop("unexpected request"))
  for (f in list(hf_create_endpoint, hf_update_endpoint, hf_resume_endpoint,
                 hf_pause_endpoint, hf_scale_endpoint_to_zero, hf_delete_endpoint,
                 hf_with_endpoint)) {
    expect_error(f("demo"), "confirm = TRUE")
    expect_error(f("demo", confirm = 1), "confirm = TRUE")
  }
  expect_error(hf_get_endpoint("../demo", namespace = "team", token = "t"), "name")
  expect_error(hf_list_endpoints(namespace = "../team", token = "t"), "namespace")
  expect_error(hf_wait_endpoint("demo", timeout = -1), "timeout")
  expect_error(hf_update_endpoint("demo", confirm = TRUE), "scaling")
  expect_error(hf_update_endpoint("demo", scale_to_zero_timeout = 1, confirm = TRUE), "15")
  expect_error(hf_update_endpoint("demo", min_replica = 2, max_replica = 1,
                                  confirm = TRUE), "replica")
})

test_that("list follows opaque cursors and returns stable empty results", {
  paths <- character()
  httr2::local_mocked_responses(function(req) {
    paths <<- c(paths, req$url)
    switch(length(paths),
      endpoint_response(paste0('{"items":[', endpoint_json(), '],"nextCursor":"a/b"}')),
      endpoint_response(paste0('{"items":[', endpoint_json("paused"), ']}')),
      endpoint_response('{"items":[],"totalItems":0}')
    )
  })
  rows <- hf_list_endpoints(namespace = "team", token = "t")
  expect_equal(rows$state, c("running", "paused"))
  expect_equal(rows$namespace, rep("team", 2))
  expect_match(paths[2], "cursor=a%2Fb", ignore.case = TRUE)
  empty <- hf_list_endpoints(namespace = "team", token = "t")
  expect_identical(names(empty), names(rows))
  expect_equal(nrow(empty), 0L)
})

test_that("creation checks prices and availability before sending one private POST", {
  writes <- list()
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "/compute/team")) return(endpoint_catalog())
    writes[[length(writes) + 1L]] <<- req
    endpoint_response(endpoint_json("pending"))
  })
  create <- function(...) {
    hf_create_endpoint("demo", "org/model", "audio-classification", "intel-spr", "x4",
                       namespace = "team", token = "t", confirm = TRUE, ...)
  }
  h <- hf_endpoint_hardware(namespace = "team", token = "t")
  expect_equal(h$region, c("us", "eu"))
  expect_equal(h$hourly_usd, c(0.134, 0.134))
  expect_error(create(max_hourly_usd = 0.20, max_replica = 2), "exceeds")
  expect_error(create(region = "eu"), "available")
  expect_error(create(min_replica = -1), "min_replica")
  expect_error(create(env = list(123)), "env")
  expect_length(writes, 0)
  ep <- create(max_hourly_usd = 0.14, revision = "main")
  expect_equal(ep$state, "pending")
  expect_length(writes, 1)
  expect_equal(writes[[1]]$method, "POST")
  expect_equal(writes[[1]]$url, "https://api.endpoints.huggingface.cloud/v2/endpoint/team")
  payload <- writes[[1]]$body$data
  expect_identical(payload$type, "private")
  expect_identical(payload$compute$scaling,
                   list(minReplica = 0L, maxReplica = 1L, scaleToZeroTimeout = 15L))
  expect_equal(payload$model$revision, "main")
  expect_equal(names(payload$model$image), "huggingface")
})

test_that("lifecycle calls use the correct verbs and send only requested changes", {
  calls <- list()
  httr2::local_mocked_responses(function(req) {
    calls[[length(calls) + 1L]] <<- req
    if (identical(req$method, "DELETE")) return(endpoint_response("{}"))
    endpoint_response(endpoint_json())
  })
  for (f in list(hf_pause_endpoint, hf_resume_endpoint, hf_scale_endpoint_to_zero)) {
    f("demo", namespace = "team", confirm = TRUE, token = "t")
  }
  hf_update_endpoint("demo", max_replica = 2, namespace = "team", confirm = TRUE, token = "t")
  expect_true(hf_delete_endpoint("demo", namespace = "team", confirm = TRUE, token = "t"))
  expect_equal(vapply(calls, function(x) x$method, ""), c(rep("POST", 3), "PUT", "DELETE"))
  expect_equal(vapply(calls, function(x) basename(x$url), ""),
               c("pause", "resume", "scale-to-zero", "demo", "demo"))
  expect_identical(calls[[4]]$body$data, list(compute = list(scaling = list(maxReplica = 2L))))
})

test_that("polling handles cold starts, failures, deletion and timeout", {
  replies <- list(endpoint_response(endpoint_json("pending")),
                  endpoint_response(endpoint_json()),
                  endpoint_response(endpoint_json("failed")),
                  endpoint_response('{"error":"gone"}', 404L))
  i <- 0L
  httr2::local_mocked_responses(function(req) {
    i <<- i + 1L
    replies[[i]]
  })
  wait <- function(...) hf_wait_endpoint("demo", namespace = "team", token = "t",
                                          poll_interval = 0.01, ...)
  expect_equal(wait()$url, "https://example.invalid")
  expect_error(wait(), "failed")
  expect_true(wait(state = "deleted"))
  # A one-millisecond budget must expire before another HTTP request.
  expect_error(wait(timeout = 0.001), "Timed out")
  expect_identical(i, 4L)
})

test_that("temporary endpoints are cleaned up after errors, never after conflicts", {
  calls <- character()
  conflict <- FALSE
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "/compute/team")) return(endpoint_catalog())
    if (length(calls) && utils::tail(calls, 1) == "DELETE" &&
        identical(req$method, "GET")) return(endpoint_response('{"error":"gone"}', 404L))
    calls <<- c(calls, req$method %||% "GET")
    if (identical(req$method, "POST") && conflict) return(endpoint_response('{"error":"exists"}', 409L))
    if (identical(req$method, "DELETE")) return(endpoint_response("{}"))
    endpoint_response(endpoint_json())
  })
  run <- function(fn) hf_with_endpoint(
    "demo", model = "org/model", task = "audio-classification",
    instance_type = "intel-spr", instance_size = "x4", fn = fn,
    namespace = "team", token = "t", confirm = TRUE
  )
  expect_equal(run(function(ep) ep$name), "demo")
  expect_equal(utils::tail(calls, 1), "DELETE")
  expect_error(run(function(ep) stop("inference failed")), "inference failed")
  expect_equal(sum(calls == "DELETE"), 2)
  conflict <- TRUE
  expect_error(run(identity), "409|exists")
  expect_equal(sum(calls == "DELETE"), 2)
})

test_that("replacement and cleanup failures are reported without masking callback errors", {
  created <- "original"
  deleted <- 0L
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "/compute/team")) return(endpoint_catalog())
    if (identical(req$method, "DELETE")) {
      deleted <<- deleted + 1L
      return(endpoint_response('{"error":"denied"}', 403L))
    }
    endpoint_response(endpoint_json(created = created))
  })
  run <- function(fn) hf_with_endpoint(
    "demo", model = "org/model", task = "audio-classification",
    instance_type = "intel-spr", instance_size = "x4", fn = fn,
    namespace = "team", token = "t", confirm = TRUE
  )
  expect_error(run(function(ep) created <<- "replacement"), "identity changed")
  expect_equal(deleted, 0L)
  expect_error(run(identity), "Could not verify cleanup")
  expect_warning(expect_error(run(function(ep) stop("callback failed")), "callback failed"),
                 "Could not verify cleanup")
  expect_equal(deleted, 2L)
})

test_that("temporary startup failure cleans up before any inference", {
  deleted <- FALSE
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "/compute/team")) return(endpoint_catalog())
    if (identical(req$method, "DELETE")) deleted <<- TRUE
    if (deleted) {
      if (identical(req$method, "DELETE")) return(endpoint_response("{}"))
      return(endpoint_response('{"error":"deleted"}', 404L))
    }
    endpoint_response(endpoint_json("failed"))
  })
  expect_error(hf_with_endpoint(
    "demo", model = "org/model", task = "audio-classification",
    instance_type = "intel-spr", instance_size = "x4",
    fn = function(ep) stop("unexpected callback"), namespace = "team",
    token = "t", confirm = TRUE
  ), "demo failed")
  expect_true(deleted)
})

test_that("management uses the authenticated owner and never forwards billing headers", {
  withr::local_envvar(HF_BILL_TO = "other-org")
  httr2::local_mocked_responses(function(req) {
    if (endsWith(req$url, "whoami-v2")) return(endpoint_response('{"name":"owner"}'))
    expect_equal(req$url, "https://api.endpoints.huggingface.cloud/v2/endpoint/owner/demo")
    expect_false("x-hf-bill-to" %in% tolower(names(req$headers)))
    obj <- jsonlite::parse_json(endpoint_json())
    obj$model$env <- list(value = "unsuitable-for-printing")
    endpoint_response(jsonlite::toJSON(obj, auto_unbox = TRUE))
  })
  result <- hf_get_endpoint("demo", token = "t")
  expect_equal(result$namespace, "owner")
  expect_false(any(grepl("unsuitable-for-printing", unlist(result))))
})
