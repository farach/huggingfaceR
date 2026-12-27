skip_if_no_python <- function() {
  skip_if_not_installed("reticulate")
  # Respect an active interpreter or an explicit choice. On Windows the
  # user's virtualenv directory can be outside R's home directory.
  if (!reticulate::py_available() &&
      !any(nzchar(Sys.getenv(c("RETICULATE_PYTHON", "RETICULATE_PYTHON_ENV", "VIRTUAL_ENV"))))) {
    env <- "huggingfaceR"
    if (.Platform$OS.type == "windows" && !reticulate::virtualenv_exists(env)) {
      env <- file.path(Sys.getenv("USERPROFILE"), ".virtualenvs", env)
    }
    if (reticulate::virtualenv_exists(env)) {
      reticulate::use_virtualenv(env, required = FALSE)
    }
  }
  skip_if_not(reticulate::py_available(initialize = TRUE), "Python not available")
  util <- reticulate::import("importlib.util")
  skip_if(is.null(util$find_spec("transformers")), "transformers not installed")
  skip_if(is.null(util$find_spec("torch")), "torch not installed")
}

test_that("load model fails if not given correct model name", {
  skip_on_cran()
  skip_if_no_python()

  expect_error(hf_load_pipeline(model_id = "x not a model x"))
})

# Tokenizer tests
test_that("tokenizer loads and works correctly", {
  skip_on_cran()
  skip_if_no_python()

  tokenizer <- hf_load_tokenizer("distilbert-base-uncased")

  # incorrect model not loaded
  expect_false(stringr::str_detect(as.character(tokenizer), "GPT|gpt"))
  # tokenizer loads correct model
  expect_true(stringr::str_detect(as.character(tokenizer), "distilbert"))
  # load tokenizer function loads correctly
  expect_true("vocab" %in% names(tokenizer))
  # tokenizer loads fast by default
  expect_true(tokenizer$is_fast)
  expect_equal(tokenizer$tokenize("Hello world"), c("hello", "world"))
})

test_that("tokenizer use_fast parameter works", {
  skip_on_cran()
  skip_if_no_python()

  slow_tokenizer <- hf_load_tokenizer("distilbert-base-uncased", use_fast = FALSE)
  expect_false(slow_tokenizer$is_fast)
  expect_equal(slow_tokenizer$tokenize("Hello world"), c("hello", "world"))
})

# AutoModel tests
test_that("Question Answering AutoModel loads correctly", {
  skip_on_cran()
  skip_if_no_python()

  qa_model <- hf_load_AutoModel_for_task(
    model_type = "AutoModelForQuestionAnswering",
    model_id = "deepset/roberta-base-squad2"
  )
  expect_true(stringr::str_detect(as.character(qa_model$config), "QuestionAnswering"))
})

test_that("Sentiment classification AutoModel loads correctly", {
  skip_on_cran()
  skip_if_no_python()

  sent_model <- hf_load_AutoModel_for_task(
    model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest",
    model_type = "AutoModelForSequenceClassification"
  )

  # Model is of Sequence Classification type
  expect_true(stringr::str_detect(as.character(sent_model$config), "ForSequenceClass"))
  # Sentiment model outputs 3 classes
  expect_equal(sent_model$config$num_labels, 3)
  # Sentiment model has label2id and id2label
  expect_true("label2id" %in% names(sent_model$config))
  expect_true("id2label" %in% names(sent_model$config))
})

# Pipeline tests
test_that("hf_load_pipeline loads correctly", {
  skip_on_cran()
  skip_if_no_python()

  pipe <- hf_load_pipeline(model_id = "distilbert-base-uncased")

  # loads tokenizer
  expect_true(stringr::str_detect(as.character(pipe$tokenizer), "distilb"))
  # does not load incorrect model
  expect_false(stringr::str_detect(as.character(pipe$model), "GPT|gpt"))
  # loads correct model
  expect_true(stringr::str_detect(as.character(pipe$model), "distilb"))
  predictions <- pipe("Paris is the capital of [MASK].", top_k = 3L)
  expect_true("france" %in% vapply(predictions, function(x) x$token_str, character(1)))
})

test_that("hf_load_pipeline task argument works", {
  skip_on_cran()
  skip_if_no_python()

  pipe_qa <- hf_load_pipeline(model_id = "deepset/roberta-base-squad2", task = "question-answering")
  expect_equal(pipe_qa$task, "question-answering")
  result <- pipe_qa(
    question = "What is the capital of France?",
    context = "Paris is the capital of France."
  )
  expect_identical(result$answer, "Paris")
})
