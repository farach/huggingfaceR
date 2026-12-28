# Run from the repo root with the source version installed in .libPaths().
# Rscript --vanilla scripts/test-examples.R public    # no token or charges
# Rscript scripts/test-examples.R account            # authenticated reads
# Rscript scripts/test-examples.R inference          # billed text requests
# Rscript scripts/test-examples.R media              # billed audio, images and video
# Rscript scripts/test-examples.R endpoint           # two trusted deployments
#
# Run the actual labeled examples, including chunks disabled while building
# the site. Never run installation, credential setup or remote write chunks.
groups <- commandArgs(trailingOnly = TRUE)
if (!length(groups)) groups <- "public"
stopifnot(all(groups %in% c("public", "account", "inference", "media", "endpoint")))
if (identical(groups, "public")) Sys.unsetenv(c("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
if ("endpoint" %in% groups) {
  stopifnot(all(nzchar(Sys.getenv(c("HF_EMBEDDING_ENDPOINT", "HF_AUDIO_ENDPOINT")))))
}
library(huggingfaceR)
version <- unname(read.dcf("DESCRIPTION")[1, "Version"])
stopifnot(identical(as.character(packageVersion("huggingfaceR")), version))
cat("Testing", version, "from", find.package("huggingfaceR"), "\n")

probability <- function(x) is.numeric(x) && length(x) == 1L && x >= 0 && x <= 1
checks <- alist(
  public_imdb = nrow(labels) == 5 && !"text" %in% names(labels),
  public_identifiers = "distilbert/distilbert-base-uncased" %in% ids$model &&
    any(grepl("^dataset:.*imdb", imdb_tags, ignore.case = TRUE)),
  public_tag_lookup = any(startsWith(tags, "dataset:")) &&
    length(repos$dataset_id) > 0,
  public_model_ids = "distilbert" %in% authors &&
    "distilbert/distilbert-base-uncased" %in% ids$model,
  public_tag_filters = "en" %in% languages && "transformers" %in% libraries &&
    "license:mit" %in% licenses,
  public_filtered = nrow(models) > 0 && nrow(models) <= 5 &&
    all(c("model_id", "task") %in% names(models)),
  public_catalog = nrow(candidates) > 0,
  public_search = nrow(models) > 0 && nrow(models) <= 3,
  public_download = nrow(files) > 0 && file.size(readme) > 0,
  public_model = any(routes$model_id == chat_model),
  public_metadata = "test" %in% splits$split && size$num_rows > 0 && nzchar(metadata$name),
  public_shards = nrow(test_files) > 0 && sum(test_files$size) > 0,
  public_projection = nrow(sample_labels) == 20 &&
    setequal(names(sample_labels), c("label", ".dataset", ".split")),
  public_tree = nrow(parts) == 2 && all(startsWith(parts$path, "plain_text/")),
  public_discovery = nrow(spaces) > 0 && nrow(papers) > 0,
  account_balance = is.numeric(balance$balanceUsd),
  account_credits = is.numeric(credits$balanceUsd),
  inference_details = nzchar(answer$content[[1]]) && "usage" %in% names(answer),
  inference_decision = probability(ticket$answers$damage$noul),
  inference_vectors = identical(is.na(vectors$n_dims), c(FALSE, TRUE, FALSE)),
  inference_reviews = identical(value$id, reviews$id) &&
    identical(value$sentiment_label[1:2], c("POSITIVE", "NEGATIVE")) &&
    !anyNA(value$sentiment_label) && all(is.finite(value$sentiment_score)),
  inference_recipe = value[1] == 4 && value[2] > 1,
  inference_search = nrow(value) == 2 && all(is.finite(value$similarity)),
  inference_embeddings = identical(encoded$text, queries) && is.finite(value$similarity),
  inference_chat = nzchar(reply$content[[1]]) && "finish_reason" %in% names(reply),
  inference_responses = length(messages) > 0 && length(messages[[1]]$content) > 0,
  inference_messages = length(blocks$content) > 0,
  inference_session = length(tutor$history) == 4 && nzchar(value),
  inference_stream = length(pieces) > 0,
  inference_routing = decision$answers$team$choice %in% c("returns", "shipping") &&
    length(decision$answers$team$probabilities) == 2 && probability(decision$answers$damaged$noul),
  endpoint_embeddings = all(compact$n_dims == 256L),
  endpoint_audio = nrow(sounds) > 0 && all(is.finite(sounds$score)),
  media_speech = file.size(spoken$path) > 0 && nzchar(heard$text[[1]]),
  media_segment = length(regions$mask) > 0 && file.size(mask_file) > 0,
  media_edit = all(file.size(c(lake$path, sunset$path)) > 0),
  media_video = file.size(video$path) > 0 && startsWith(video$content_type, "video/")
)

files <- c("README.Rmd", list.files("vignettes", pattern = "[.]Rmd$", full.names = TRUE))
tested <- character()
parsed <- 0L
for (file in files) {
  lines <- readLines(file, warn = FALSE, encoding = "UTF-8")
  starts <- grep("^```[{]r([ ,}]|$)", lines)
  ends <- grep("^```[[:space:]]*$", lines)
  for (i in starts) {
    end <- min(ends[ends > i])
    code <- parse(text = lines[seq.int(i + 1L, end - 1L)])
    parsed <- parsed + 1L
    label <- sub("^```[{]r +([^, }]+).*", "\\1", lines[i])
    if (!sub("-.*", "", label) %in% groups) next
    key <- chartr("-", "_", label)
    cat(file, label, "... ")
    stopifnot(key %in% names(checks), !key %in% tested)
    env <- new.env(parent = environment())
    env$value <- eval(code, env)
    stopifnot(isTRUE(eval(checks[[key]], env)))
    cat("OK\n")
    tested <- c(tested, key)
  }
}
expected <- names(checks)[sub("_.*", "", names(checks)) %in% groups]
stopifnot(length(tested) > 0L, setequal(tested, expected))
cat("Parsed", parsed, "chunks and executed", length(tested), "examples.\n")
