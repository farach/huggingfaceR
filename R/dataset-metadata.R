#' Inspect a Dataset Before Downloading It
#'
#' Discover available splits, measure their size, inspect Parquet shards or
#' retrieve a machine-readable Croissant description. None loads the rows.
#'
#' @inheritParams hf_load_dataset
#' @param config Optional configuration name. NULL returns all configurations.
#' @returns `hf_dataset_size()` returns the viewer response including
#'   `size$dataset`, `size$configs` and `size$splits` when available.
#'   `hf_dataset_splits()` and `hf_dataset_parquet()` return tibbles with
#'   one row per split or file, respectively. Their `partial`, `pending` and
#'   `failed` attributes describe viewer coverage. `hf_dataset_croissant()`
#'   returns the decoded JSON-LD list.
#' @examples
#' \dontrun{
#' hf_dataset_splits("stanfordnlp/imdb")
#' hf_dataset_size("stanfordnlp/imdb")$size$dataset
#' hf_dataset_parquet("stanfordnlp/imdb", config = "plain_text")
#' hf_dataset_croissant("stanfordnlp/imdb")
#' }
#' @export
hf_dataset_size <- function(dataset, config = NULL, token = NULL) {
  hf_viewer_metadata("size", dataset, config, token)
}

#' @rdname hf_dataset_size
#' @export
hf_dataset_splits <- function(dataset, token = NULL) {
  hf_viewer_metadata("splits", dataset, NULL, token, "splits")
}

#' @rdname hf_dataset_size
#' @export
hf_dataset_parquet <- function(dataset, config = NULL, token = NULL) {
  hf_viewer_metadata("parquet", dataset, config, token, "parquet_files")
}

#' @rdname hf_dataset_size
#' @export
hf_dataset_croissant <- function(dataset, token = NULL) {
  token <- hf_get_token(token)
  id <- hf_viewer_dataset(dataset, token)$dataset
  hf_hub_get_json(hf_repo_api_url("dataset", id, "croissant"), token = token)
}

hf_viewer_metadata <- function(endpoint, dataset, config, token, field = NULL) {
  token <- hf_get_token(token)
  target <- hf_viewer_dataset(dataset, token)
  query <- list(dataset = target$dataset)
  query$config <- config
  response <- hf_viewer_request(
    endpoint, query, token,
    hf_viewer_error_body(target$dataset, unresolved_short_name = target$unresolved)
  ) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
  if (is.null(field)) return(response)
  rows <- hf_rows_to_tibble(response[[field]])
  for (key in c("partial", "pending", "failed")) attr(rows, key) <- response[[key]]
  rows
}
