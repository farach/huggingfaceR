test_that("batch_vector splits correctly", {
  expect_error(batch_vector(letters, 0), "positive integer")
  expect_error(batch_vector(letters, 1.5), "positive integer")
  # Empty input
  result <- batch_vector(character(), 10)
  expect_equal(length(result), 0)

  # Single batch
  result <- batch_vector(letters[1:5], 10)
  expect_equal(length(result), 1)
  expect_equal(result[[1]]$value, letters[1:5])
  expect_equal(result[[1]]$indices, 1:5)

  # Multiple batches
  result <- batch_vector(letters[1:10], 3)
  expect_equal(length(result), 4)  # 3 + 3 + 3 + 1
  expect_equal(result[[1]]$value, letters[1:3])
  expect_equal(result[[1]]$indices, 1:3)
  expect_equal(result[[4]]$value, letters[10])
  expect_equal(result[[4]]$indices, 10)
})

test_that("batch_vector preserves order", {
  x <- c("z", "y", "x", "w", "v")
  result <- batch_vector(x, 2)

  # Reconstruct original
  reconstructed <- unlist(purrr::map(result, ~ .x$value))
  expect_equal(reconstructed, x)

  # Indices are sequential
  all_indices <- unlist(purrr::map(result, ~ .x$indices))
  expect_equal(all_indices, 1:5)
})

test_that("hf_build_request creates valid request", {
  skip_on_cran()

  req <- hf_build_request(
    model_id = "test/model",
    inputs = "test input",
    token = "test_token"
  )

  expect_s3_class(req, "httr2_request")
  expect_true(grepl("test/model", req$url))
})

test_that("hf_build_request handles parameters", {
  skip_on_cran()

  req <- hf_build_request(
    model_id = "test/model",
    inputs = "test",
    parameters = list(candidate_labels = c("a", "b"))
  )

  expect_s3_class(req, "httr2_request")
})

test_that("hf_perform_batch returns empty tibble for empty input", {
  skip_on_cran()

  result <- hf_perform_batch(list(), integer(), max_active = 5)

  expect_s3_class(result, "tbl_df")
  expect_equal(nrow(result), 0)
  expect_true(all(c(".input_idx", "response", ".error", ".error_msg") %in% names(result)))
})

test_that("batch and single text calls retain the provider's billing instructions", {
  httr2::local_mocked_responses(function(req) {
    httr2::response(402L, headers = list("Content-Type" = "application/json"),
                    body = charToRaw('{"error":{"message":"Verify your card with 3D Secure"}}'))
  })
  result <- hf_classify_batch("test", endpoint_url = "https://test.example",
                              token = "fake", progress = FALSE)
  expect_true(result$.error)
  expect_match(result$.error_msg, "Verify your card")
  expect_false(grepl("used up", result$.error_msg))
  expect_error(hf_embed("test", endpoint_url = "https://test.example",
                        token = "fake"), "Verify your card")
})

batch_test_request <- function(path) {
  httr2::request(paste0("https://router.example/", path)) |>
    httr2::req_retry(max_tries = 3, is_transient = hf_is_transient)
}

test_that("hf_perform_batch bounds retries for persistent transient errors", {
  calls <- 0L
  httr2::local_mocked_responses(function(req) {
    calls <<- calls + 1L
    if (calls > 20L) stop("runaway retries")
    httr2::response(status_code = 503)
  })
  waits <- numeric()
  testthat::local_mocked_bindings(hf_sleep = function(seconds) {
    waits <<- c(waits, seconds)
  })

  result <- hf_perform_batch(
    list(batch_test_request("a"), batch_test_request("b")),
    input_indices = c(4L, 7L),
    progress = FALSE,
    max_tries = 3L
  )

  expect_equal(calls, 6L)
  expect_equal(waits, c(2, 4))
  expect_equal(result$.input_idx, c(4L, 7L))
  expect_true(all(result$.error))
  expect_true(all(grepl("503", result$.error_msg)))
})

test_that("hf_perform_batch retries only the transient failures", {
  seen <- character()
  httr2::local_mocked_responses(function(req) {
    path <- sub(".*/", "", req$url)
    seen <<- c(seen, path)
    if (path == "flaky" && sum(seen == "flaky") == 1L) {
      return(httr2::response(status_code = 429, headers = list("Retry-After" = "7")))
    }
    if (path == "bad") {
      return(httr2::response(status_code = 400))
    }
    httr2::response(status_code = 200, body = charToRaw("{}"))
  })
  waits <- numeric()
  testthat::local_mocked_bindings(hf_sleep = function(seconds) {
    waits <<- c(waits, seconds)
  })

  expect_message(
    result <- hf_perform_batch(
      list(batch_test_request("ok"), batch_test_request("flaky"), batch_test_request("bad")),
      input_indices = 1:3,
      progress = FALSE
    ),
    "Retrying 1 request in 7 seconds"
  )
  expect_equal(sort(seen), sort(c("ok", "flaky", "bad", "flaky")))
  expect_equal(waits, 7)
  expect_equal(result$.error, c(FALSE, FALSE, TRUE))
  expect_s3_class(result$response[[2]], "httr2_response")
  expect_true(is.na(result$.error_msg[[1]]))
})

test_that("hf_retry_delay prefers server waits and caps them", {
  err <- function(headers = list(), status = 429) {
    structure(
      class = c("httr2_http_429", "httr2_http", "httr2_error", "error", "condition"),
      list(message = "429", resp = httr2::response(status_code = status, headers = headers))
    )
  }

  expect_equal(hf_retry_delay(list(err()), attempt = 1), 2)
  expect_equal(hf_retry_delay(list(err()), attempt = 3), 8)
  expect_equal(
    hf_retry_delay(list(err(list("Retry-After" = "3")), err(list("Retry-After" = "9"))), 1),
    9
  )
  expect_equal(hf_retry_delay(list(err(list("Retry-After" = "600"))), 1), 300)
  expect_equal(hf_retry_delay(list(err(list(RateLimit = '"api";r=0;t=105'))), 1), 105)
  expect_equal(
    hf_retry_delay(list(err(list(RateLimit = '"api";r=10;t=105'), status = 503)), 1),
    2
  )
})

test_that("transport failures are retried with exponential backoff", {
  failure <- structure(
    class = c("httr2_failure", "httr2_error", "rlang_error", "error", "condition"),
    list(message = "Failed to connect", resp = NULL)
  )
  bad_request <- structure(
    class = c("httr2_http_400", "httr2_http", "httr2_error", "error", "condition"),
    list(message = "400", resp = httr2::response(status_code = 400))
  )

  expect_true(hf_is_transient_error(failure))
  expect_false(hf_is_transient_error(bad_request))
  expect_equal(hf_retry_delay(list(failure), attempt = 2), 4)
})

test_that("hf_read_chunks errors on missing directory", {
  skip_on_cran()
  skip_if_not_installed("arrow")

  expect_error(
    hf_read_chunks("/nonexistent/directory"),
    "Directory not found"
  )
})

test_that("hf_read_chunks handles empty directory", {
  skip_on_cran()
  skip_if_not_installed("arrow")

  temp_dir <- tempfile()
  dir.create(temp_dir)
  on.exit(unlink(temp_dir, recursive = TRUE))

  expect_warning(
    result <- hf_read_chunks(temp_dir),
    "No parquet files found"
  )
  expect_s3_class(result, "tbl_df")
  expect_equal(nrow(result), 0)
})

test_that("hf_write_chunk and hf_read_chunks roundtrip", {
  skip_on_cran()
  skip_if_not_installed("arrow")

  temp_dir <- tempfile()
  on.exit(unlink(temp_dir, recursive = TRUE))

  # Write a chunk
  test_data <- tibble::tibble(
    text = c("hello", "world"),
    .input_idx = 1:2,
    .error = c(FALSE, FALSE)
  )

  hf_write_chunk(test_data, temp_dir, chunk_id = 1, prefix = "test_chunk")

  # Read it back
  result <- hf_read_chunks(temp_dir)

  expect_equal(nrow(result), 2)
  expect_equal(result$text, test_data$text)
  expect_equal(result$.input_idx, test_data$.input_idx)
})

test_that("hf_get_existing_chunks finds chunk files", {
  skip_on_cran()
  skip_if_not_installed("arrow")

  temp_dir <- tempfile()
  dir.create(temp_dir)
  on.exit(unlink(temp_dir, recursive = TRUE))

  # Create some chunk files
  test_data <- tibble::tibble(x = 1)
  hf_write_chunk(test_data, temp_dir, 1, prefix = "embed_chunk")
  hf_write_chunk(test_data, temp_dir, 3, prefix = "embed_chunk")
  hf_write_chunk(test_data, temp_dir, 5, prefix = "embed_chunk")

  existing <- hf_get_existing_chunks(temp_dir, prefix = "embed_chunk")

  expect_equal(sort(existing), c(1, 3, 5))
})

test_that("hf_get_existing_chunks returns empty for missing dir", {
  result <- hf_get_existing_chunks("/nonexistent/dir", prefix = "chunk")
  expect_equal(length(result), 0)
})
