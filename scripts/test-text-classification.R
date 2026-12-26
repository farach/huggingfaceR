# Test Script for text-classification.Rmd Vignette
#
# Executes all code from the vignette to verify correctness.
#
# Usage:
#   Rscript scripts/test-text-classification.R
#   Rscript scripts/test-text-classification.R --installed
#
# Prerequisites:
#   - A valid Hugging Face token in .Renviron (HUGGING_FACE_HUB_TOKEN)
#   - Packages: huggingfaceR, dplyr, tidyr

if ("--installed" %in% commandArgs(trailingOnly = TRUE)) {
  library(huggingfaceR)
} else {
  devtools::load_all()
}
library(dplyr)
library(tidyr)

# --- Token discovery ---
if (Sys.getenv("HUGGING_FACE_HUB_TOKEN") == "") {
  renviron_paths <- c(
    file.path(Sys.getenv("HOME"), ".Renviron"),
    file.path(Sys.getenv("USERPROFILE"), "Documents", ".Renviron"),
    file.path(Sys.getenv("USERPROFILE"),
              "OneDrive - Microsoft", "Documents", ".Renviron"),
    file.path(path.expand("~"), ".Renviron")
  )
  for (p in renviron_paths) {
    if (file.exists(p)) {
      readRenviron(p)
      if (Sys.getenv("HUGGING_FACE_HUB_TOKEN") != "") break
    }
  }
  if (Sys.getenv("HUGGING_FACE_HUB_TOKEN") == "") {
    stop("No HUGGING_FACE_HUB_TOKEN found.")
  }
}

# --- Test infrastructure ---
results <- list()
test <- function(name, expr) {
  cat(sprintf("  %-55s", name))
  result <- tryCatch(
    {
      val <- eval(expr)
      cat("[PASS]\n")
      results[[name]] <<- list(status = "PASS", value = val)
      val
    },
    error = function(e) {
      cat(sprintf("[FAIL] %s\n", conditionMessage(e)))
      results[[name]] <<- list(status = "FAIL", error = conditionMessage(e))
      NULL
    }
  )
  invisible(result)
}

check <- function(condition, msg = "assertion failed") {
  if (!isTRUE(condition)) stop(msg, call. = FALSE)
}

cat("=== Text Classification Vignette Test ===\n\n")

# ============================================================
# Section: Sentiment Analysis with hf_classify()
# ============================================================
cat("Sentiment Analysis\n")

test("hf_classify single text", {
  result <- hf_classify("I love using R for data science!")
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 1, "expected 1 row")
  check(all(c("text", "label", "score") %in% names(result)))
  check(result$label[1] == "POSITIVE", "expected POSITIVE")
  check(result$score[1] > 0.9, "expected score > 0.9")
  result
})

test("hf_classify batch (5 texts)", {
  reviews <- c(
    "This product exceeded my expectations",
    "Terrible customer service, never again",
    "It works fine, nothing remarkable",
    "Absolutely brilliant design",
    "Waste of money"
  )
  result <- hf_classify(reviews)
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 5, "expected 5 rows")
  check(all(c("text", "label", "score") %in% names(result)))
  check(!anyNA(result$label) && all(is.finite(result$score)), "missing predictions")
  result
})

test("hf_classify with alternative model (emotion)", {
  result <- hf_classify(
    "I can't believe we won the championship!",
    model = "j-hartmann/emotion-english-distilroberta-base"
  )
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) >= 1, "expected at least 1 row")
  check("label" %in% names(result))
  result
})

# ============================================================
# Section: Zero-Shot Classification
# ============================================================
cat("\nZero-Shot Classification\n")

test("hf_classify_zero_shot custom categories", {
  result <- hf_classify_zero_shot(
    "The Federal Reserve raised interest rates by 25 basis points",
    labels = c("economics", "politics", "technology", "sports")
  )
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 4, "expected 4 rows (one per label)")
  check(all(c("text", "label", "score") %in% names(result)))
  top <- result |> slice_max(score, n = 1)
  check(top$label[1] == "economics",
        sprintf("expected 'economics' top, got '%s'", top$label[1]))
  result
})

test("hf_classify_zero_shot multi-label", {
  result <- hf_classify_zero_shot(
    "This laptop has amazing graphics and runs all my games smoothly",
    labels = c("technology", "gaming", "business", "entertainment"),
    multi_label = TRUE
  )
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 4, "expected 4 rows")
  # In multi-label mode, scores are independent (can all be high)
  check(all(result$score >= 0 & result$score <= 1), "scores in [0,1]")
  result
})

test("hf_classify_zero_shot batch (3 texts)", {
  headlines <- c(
    "Stock markets reach all-time highs",
    "New vaccine shows 95% efficacy in trials",
    "Championship finals draw record viewership"
  )
  result <- hf_classify_zero_shot(
    headlines,
    labels = c("finance", "health", "sports", "politics")
  )
  check(tibble::is_tibble(result), "expected tibble")
  # 3 texts x 4 labels = 12 rows
  check(nrow(result) == 12,
        sprintf("expected 12 rows, got %d", nrow(result)))
  result
})

# ============================================================
# Section: Data Frame Workflows
# ============================================================
cat("\nData Frame Workflows\n")

test("Sentiment in mutate + unnest pipeline", {
  customer_reviews <- tibble(
    review_id = 1:4,
    product = c("Widget A", "Widget A", "Widget B", "Widget B"),
    text = c(
      "Works perfectly, great build quality",
      "Stopped working after a month",
      "Good value for the price",
      "Flimsy materials, disappointed"
    )
  )

  result <- customer_reviews |>
    mutate(sentiment = hf_classify(text)) |>
    unnest(sentiment, names_sep = "_") |>
    select(review_id, product, text, sentiment_label, sentiment_score)

  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 4, "expected 4 rows")
  check(all(c("sentiment_label", "sentiment_score") %in% names(result)))
  result
})

test("Zero-shot categorization of support tickets", {
  tickets <- tibble(
    ticket_id = 101:104,
    message = c(
      "I can't log into my account",
      "Please cancel my subscription",
      "The app crashes when I open settings",
      "How do I update my payment method?"
    )
  )

  # Classify all messages against the label set
  category_results <- hf_classify_zero_shot(
    tickets$message,
    labels = c("account access", "billing", "bug report",
               "cancellation", "feedback")
  )
  check(nrow(category_results) == 20, "expected 4 texts x 5 labels = 20 rows")

  # Keep the top category for each ticket
  categorized <<- category_results |>
    group_by(text) |>
    slice_max(score, n = 1) |>
    ungroup() |>
    left_join(tickets, by = c("text" = "message")) |>
    select(ticket_id, message = text, category = label, confidence = score)

  check(tibble::is_tibble(categorized), "expected tibble")
  check(nrow(categorized) == 4, "expected 4 rows (one per ticket)")
  check(all(c("category", "confidence") %in% names(categorized)))
  categorized
})

test("Summarize by category", {
  # Uses `categorized` from previous test
  check(!is.null(categorized), "categorized should exist from prior test")

  count_result <- categorized |> count(category, sort = TRUE)
  check(nrow(count_result) > 0, "expected category counts")

  summary_result <- categorized |>
    group_by(category) |>
    summarise(
      n = n(),
      avg_confidence = mean(confidence)
    )
  check(nrow(summary_result) > 0, "expected summary rows")
  check(all(summary_result$avg_confidence > 0), "expected positive confidence")
  summary_result
})

# ============================================================
# Section: Finding Models
# ============================================================
cat("\nFinding Models\n")

test("hf_search_models for text-classification", {
  result <- hf_search_models(task = "text-classification", limit = 5)
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 5, "expected 5 rows")
  check("model_id" %in% names(result))
  result
})

# ============================================================
# Section: Processing at Scale (Batch Functions)
# ============================================================
cat("\nProcessing at Scale\n")

test("hf_classify_batch parallel (10 texts)", {
  reviews <- c(
    "Excellent product, highly recommend",
    "Terrible experience, never again",
    "Good value for money",
    "Complete waste of time",
    "Amazing quality and fast shipping",
    "Disappointing, not as described",
    "Works perfectly, very happy",
    "Broke after one day",
    "Best purchase ever",
    "Would not recommend to anyone"
  )
  result <- hf_classify_batch(reviews, batch_size = 5, max_active = 2, progress = FALSE)
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 10, sprintf("expected 10 rows, got %d", nrow(result)))
  check(all(c("text", "label", "score", ".input_idx", ".error", ".error_msg") %in% names(result)),
        "expected all batch columns")
  check(all(result$.input_idx == 1:10), "input indices should be 1:10")
  check(sum(result$.error) == 0, "expected no errors")
  check(all(result$label %in% c("POSITIVE", "NEGATIVE")), "expected POSITIVE/NEGATIVE labels")
  result
})

test("hf_classify_batch error tracking columns", {
  result <- hf_classify_batch(c("test text"), batch_size = 1, max_active = 1, progress = FALSE)
  check(".error" %in% names(result), "expected .error column")
  check(".error_msg" %in% names(result), "expected .error_msg column")
  check(is.logical(result$.error), ".error should be logical")
  result
})

test("hf_classify_zero_shot_batch parallel (5 texts)", {
  headlines <- c(
    "Stock markets surge to record highs",
    "New treatment shows promise for cancer patients",
    "Team wins championship in overtime thriller",
    "Scientists discover high-speed Internet impacts climate",
    "Election results spark debate over policy"
  )
  labels <- c("finance", "health", "sports", "technology", "politics")

  result <- hf_classify_zero_shot_batch(
    headlines,
    labels = labels,
    max_active = 2,
    progress = FALSE
  )
  check(tibble::is_tibble(result), "expected tibble")
  # 5 texts x 5 labels = 25 rows
  check(nrow(result) == 25, sprintf("expected 25 rows, got %d", nrow(result)))
  check(all(c("text", "label", "score", ".input_idx", ".error") %in% names(result)))

  # Check top category for first headline (should be finance)
  first_headline <- result |> filter(.input_idx == 1) |> slice_max(score, n = 1)
  check(first_headline$label[1] == "finance",
        sprintf("expected finance for first headline, got %s", first_headline$label[1]))
  result
})

test("hf_classify_chunks with disk checkpoints", {
  if (!requireNamespace("arrow", quietly = TRUE)) {
    stop("arrow not installed")
  }

  texts <- c(
    "Great product",
    "Terrible service",
    "Average quality",
    "Highly recommend",
    "Would not buy again"
  )

  output_dir <- tempfile("classify_chunks_test")

  # Process with chunks
  hf_classify_chunks(
    texts,
    output_dir = output_dir,
    chunk_size = 2,
    batch_size = 2,
    max_active = 2,
    resume = FALSE,
    progress = FALSE
  )

  # Verify files were created
  files <- list.files(output_dir, pattern = "\\.parquet$")
  check(length(files) == 3, sprintf("expected 3 chunk files, got %d", length(files)))

  # Read chunks back
  result <- hf_read_chunks(output_dir)
  check(tibble::is_tibble(result), "expected tibble")
  check(nrow(result) == 5, sprintf("expected 5 rows, got %d", nrow(result)))
  check(all(c("text", "label", "score", ".input_idx") %in% names(result)))
  check(!anyNA(result$label) && all(is.finite(result$score)), "missing saved predictions")

  # Clean up
  unlink(output_dir, recursive = TRUE)
  result
})

test("hf_classify_chunks resume capability", {
  if (!requireNamespace("arrow", quietly = TRUE)) {
    stop("arrow not installed")
  }

  texts <- c("good product", "bad product", "okay product", "great product")
  output_dir <- tempfile("classify_resume_test")

  # First run
  hf_classify_chunks(texts, output_dir, chunk_size = 2, batch_size = 2,
                     max_active = 1, resume = FALSE, progress = FALSE)

  # Check the saved files without relying on an unexported helper.
  existing <- list.files(output_dir, pattern = "^classify_chunk_[0-9]+[.]parquet$",
                         full.names = TRUE)
  check(length(existing) == 2, "expected 2 chunks after first run")
  saved <- file.mtime(existing)

  # Second run with resume should skip existing
  hf_classify_chunks(texts, output_dir, chunk_size = 2, batch_size = 2,
                     max_active = 1, resume = TRUE, progress = FALSE)

  result <- hf_read_chunks(output_dir)
  check(nrow(result) == 4, "expected 4 rows after resume")
  check(identical(saved, file.mtime(existing)), "resuming overwrote existing predictions")

  unlink(output_dir, recursive = TRUE)
  result
})

# ============================================================
# Summary
# ============================================================
cat("\n=== Results ===\n\n")

pass <- sum(sapply(results, function(r) r$status == "PASS"))
fail <- sum(sapply(results, function(r) r$status == "FAIL"))
total <- length(results)

cat(sprintf("  PASS: %d / %d\n", pass, total))
cat(sprintf("  FAIL: %d / %d\n", fail, total))

if (fail > 0) {
  cat("\nFailed tests:\n")
  for (name in names(results)) {
    if (results[[name]]$status == "FAIL") {
      cat(sprintf("  - %s: %s\n", name, results[[name]]$error))
    }
  }
  cat("\n")
  quit(status = 1)
} else {
  cat("\nAll tests passed.\n")
}
