test_that("hf_classify_batch returns correct structure for empty input", {
  skip_on_cran()

  result <- hf_classify_batch(character())

  expect_s3_class(result, "tbl_df")
  expect_equal(nrow(result), 0)
  expect_true(all(c("text", "label", "score", ".input_idx", ".error", ".error_msg") %in% names(result)))
})

test_that("hf_classify_batch returns tibble with correct columns", {
  skip_on_cran()

  result <- hf_classify_batch(character())

  expected_cols <- c("text", "label", "score", ".input_idx", ".error", ".error_msg")
  expect_true(all(expected_cols %in% names(result)))
})

test_that("hf_classify_chunks requires arrow package", {
  skip_on_cran()
  skip_if(requireNamespace("arrow", quietly = TRUE))

  expect_error(
    hf_classify_chunks("test", output_dir = tempfile()),
    "arrow"
  )
})

test_that("hf_classify_chunks handles empty input", {
  skip_on_cran()
  skip_if_not_installed("arrow")

  temp_dir <- tempfile()

  expect_message(
    result <- hf_classify_chunks(character(), output_dir = temp_dir),
    "No texts to process"
  )

  expect_equal(result, temp_dir)
})

test_that("hf_classify_zero_shot_batch requires labels", {
  skip_on_cran()

  expect_error(
    hf_classify_zero_shot_batch("test text", labels = character()),
    "At least one label"
  )
})

test_that("hf_classify_zero_shot_batch returns correct structure for empty input", {
  skip_on_cran()

  result <- hf_classify_zero_shot_batch(
    character(),
    labels = c("positive", "negative")
  )

  expect_s3_class(result, "tbl_df")
  expect_equal(nrow(result), 0)
  expect_true(all(c("text", "label", "score", ".input_idx", ".error", ".error_msg") %in% names(result)))
})

test_that("hf_classify_batch batch_size parameter works", {
  skip_on_cran()

  result <- hf_classify_batch(character(), batch_size = 50L)
  expect_s3_class(result, "tbl_df")
})

test_that("hf_classify_batch max_active parameter works", {
  skip_on_cran()

  result <- hf_classify_batch(character(), max_active = 5L)
  expect_s3_class(result, "tbl_df")
})

test_that("hf_classify_zero_shot_batch batch_size parameter works", {
  skip_on_cran()

  result <- hf_classify_zero_shot_batch(
    character(),
    labels = c("a", "b"),
    batch_size = 25L
  )
  expect_s3_class(result, "tbl_df")
})

test_that("hf_classify and batches keep the best label for each live API result", {
  # hf-inference returns a separate ranked list for each input, even when
  # the service selects only one label per review.
  payload <- paste0(
    '[[{"label":"POSITIVE","score":0.9998860359191895}],',
    '[{"label":"NEGATIVE","score":0.9996143579483032}],',
    '[{"label":"NEGATIVE","score":0.818962574005127}]]'
  )
  httr2::local_mocked_responses(function(req) {
    httr2::response(200L, headers = list("Content-Type" = "application/json"),
                    body = charToRaw(payload))
  })
  reviews <- c("This product is amazing!", "Terrible experience.", "It's okay, nothing special.")
  model <- "example/sentiment:hf-inference"
  result <- hf_classify_batch(reviews, model, token = "mock", progress = FALSE)
  expect_equal(result$label, c("POSITIVE", "NEGATIVE", "NEGATIVE"))
  expect_equal(result$score, c(0.9998860359191895, 0.9996143579483032, 0.818962574005127))
  expect_false(any(result$.error))
  texts <- append(reviews, NA_character_, after = 1L)
  tidy <- hf_classify(texts, model, token = "mock")
  expect_equal(tidy$label, c("POSITIVE", NA, "NEGATIVE", "NEGATIVE"))
  expect_equal(tidy$score, result$score[c(1, NA, 2, 3)])
})

test_that("multiple ranked labels per input cannot be mistaken for a batch", {
  payload <- paste0(
    '[[{"label":"A","score":0.9},{"label":"B","score":0.1}],',
    '[{"label":"B","score":0.8},{"label":"A","score":0.2}]]'
  )
  rows <- hf_classification_rows(jsonlite::parse_json(payload), 2L)
  expect_equal(vapply(rows, .subset2, 0, "score"), c(0.9, 0.8))
})

test_that("flat and empty rankings preserve input positions", {
  a <- list(label = "A", score = 0.9)
  b <- list(label = "B", score = 0.7)
  flat <- list(a, b)
  expect_equal(hf_classification_rows(flat, 1L), list(a))
  expect_equal(hf_classification_rows(flat, 2L), flat)
  rows <- hf_classification_rows(list(list(a), list(), list(b)), 3L)
  expect_equal(vapply(rows, .subset2, "", "label"), c("A", NA, "B"))
})

test_that("NA reviews never reach the API or invalidate adjacent predictions", {
  sent <- list()
  httr2::local_mocked_responses(function(req) {
    inputs <- req$body$data$inputs
    sent[[length(sent) + 1L]] <<- inputs
    if (anyNA(inputs)) {
      return(httr2::response(400L, headers = list("Content-Type" = "application/json"),
                             body = charToRaw('{"error":"You need to specify text."}')))
    }
    items <- lapply(inputs, function(x) list(list(label = toupper(x), score = 0.9)))
    httr2::response(200L, headers = list("Content-Type" = "application/json"),
                    body = charToRaw(jsonlite::toJSON(items, auto_unbox = TRUE)))
  })
  x <- c("good", NA, "bad", "great", NA)
  out <- hf_classify_batch(x, "org/model:hf-inference", token = "mock",
                           batch_size = 2L, max_active = 1L, progress = FALSE)
  expect_equal(sent, list(c("good", "bad"), "great"))
  expect_equal(out$.input_idx, seq_along(x))
  expect_equal(out$label, toupper(x))
  expect_equal(out$score, c(0.9, NA, 0.9, 0.9, NA))
  expect_false(any(out$.error))
  sent <- list()
  empty <- hf_classify_batch(rep(NA_character_, 2), "org/model:hf-inference",
                             token = "mock", progress = FALSE)
  expect_length(sent, 0L)
  expect_true(all(is.na(empty$label)))
  expect_false(any(empty$.error))
})

test_that("hf_classify_batch assembles labels in input order", {
  testthat::local_mocked_bindings(
    hf_perform_batch = mock_batch_responses(function(inputs, i) {
      items <- lapply(inputs, function(x) {
        list(label = toupper(x), score = nchar(x) / 10)
      })
      if (length(inputs) == 1L) {
        # A single text returns every label; the first is the top label.
        items <- c(items, list(list(label = "OTHER", score = 0.01)))
      }
      if (i == 3L) {
        return(NULL)
      }
      jsonlite::toJSON(list(items), auto_unbox = TRUE)
    })
  )

  result <- hf_classify_batch(
    c("a", "bb", "ccc", "dddd", "eeeee"),
    model = "org/model:hf-inference", batch_size = 2L, progress = FALSE
  )

  expect_equal(result$text, c("a", "bb", "ccc", "dddd", "eeeee"))
  expect_equal(result$label, c("A", "BB", "CCC", "DDDD", NA))
  expect_equal(result$score, c(0.1, 0.2, 0.3, 0.4, NA))
  expect_equal(result$.input_idx, 1:5)
  expect_equal(result$.error, c(FALSE, FALSE, FALSE, FALSE, TRUE))
  expect_equal(result$.error_msg[5], "HTTP 503 Service Unavailable.")
})

test_that("hf_classify_zero_shot_batch parses each response shape", {
  testthat::local_mocked_bindings(
    hf_perform_batch = mock_batch_responses(function(inputs, i) {
      switch(inputs,
        current = '[{"label":"tech","score":0.7},{"label":"food","score":0.3}]',
        legacy = '{"labels":["food","tech"],"scores":[0.6,0.4]}',
        integer = '[{"label":"food","score":1},{"label":"tech","score":0}]',
        empty = "[]",
        fails = NULL
      )
    })
  )

  texts <- c("current", "legacy", "integer", "empty", "fails")
  result <- hf_classify_zero_shot_batch(
    texts, labels = c("tech", "food"),
    model = "org/model:hf-inference", progress = FALSE
  )

  expect_equal(result$text, rep(texts, each = 2))
  expect_equal(
    result$label,
    c("tech", "food", "food", "tech", "food", "tech", NA, NA, NA, NA)
  )
  expect_type(result$score, "double")
  expect_equal(result$score, c(0.7, 0.3, 0.6, 0.4, 1, 0, NA, NA, NA, NA))
  expect_equal(result$.input_idx, rep(1:5, each = 2))
  expect_equal(result$.error, rep(c(FALSE, TRUE), c(8, 2)))
  expect_equal(
    result$.error_msg,
    rep(c(NA, "HTTP 503 Service Unavailable."), c(8, 2))
  )

  # Row-binding kept the names of a named input on `text`; so does this.
  named <- hf_classify_zero_shot_batch(
    c(first = "current", second = "fails"), labels = c("tech", "food"),
    model = "org/model:hf-inference", progress = FALSE
  )
  expect_equal(names(named$text), c("first", "first", "second", "second"))
})
