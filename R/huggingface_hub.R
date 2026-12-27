#' List Authors
#'
#' List authors of public models on the Hub. A plain search term can narrow
#' the request. Omitting the pattern or using a complex regular expression
#' can require scanning the entire model catalog.
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A character vector of matching model authors.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_authors(pattern = "^sam")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_authors <- function(pattern = NULL) {
  hf_list_model_ids(pattern, authors = TRUE)
}

#' List Datasets
#'
#' List dataset tags used by models on the Hub. For dataset repositories,
#' use \code{\link{hf_search_datasets}()}.
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A character vector of matching tag IDs, including the
#'   \code{dataset:} prefix.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_datasets("imdb")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_datasets <- function(pattern = NULL) {
  hf_list_model_tags("dataset", pattern)
}

hf_list_model_tags <- function(attribute, pattern = NULL) {
  tags <- hf_hub_get_json("https://huggingface.co/api/models-tags-by-type")[[attribute]]
  ids <- purrr::map_chr(tags, "id")
  if (is.null(pattern)) {
    return(ids)
  }

  # Accept both Hub IDs and the normalized labels used by older Hub clients.
  labels <- purrr::map_chr(tags, "label")
  normalized <- stringr::str_replace_all(labels, c(" " = "", "\\." = "_"))
  re <- stringr::regex(pattern, ignore_case = TRUE)
  matched <- stringr::str_detect(ids, re) | stringr::str_detect(labels, re) |
    stringr::str_detect(normalized, re) |
    stringr::str_detect(chartr("-", "_", normalized), re)
  ids[matched]
}

#' List Languages
#'
#' List Model Languages
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A character vector of matching language tags.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_languages("es")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_languages <- function(pattern = NULL) {
  hf_list_model_tags("language", pattern)
}

#' List Libraries
#'
#' List Model Libraries
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A character vector of matching library names.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_libraries("pytorch|tensorflow")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_libraries <- function(pattern = NULL) {
  hf_list_model_tags("library", pattern)
}

#' List Licenses
#'
#' List Model Licenses
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A character vector of matching license identifiers.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_licenses("mit")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_licenses <- function(pattern = NULL) {
  hf_list_model_tags("license", pattern)
}

#' List Models
#'
#' List public model IDs on the Hub. A plain search term can narrow the
#' request. Omitting the pattern or using a complex regular expression can
#' require scanning the entire catalog. For a limited number of results,
#' use \code{\link{hf_search_models}()}.
#' @param pattern A search term or regular expression. Defaults to NULL (return all results).
#' @returns A tibble with a `model` column containing matching model IDs.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_models("bert-base-cased")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_models <- function(pattern = NULL) {
  tibble::tibble(model = hf_list_model_ids(pattern))
}

hf_list_model_ids <- function(pattern, authors = FALSE) {
  # Restrict simple searches at the server. General regexes still need local
  # matching, so keep only the requested values from each page.
  search <- NULL
  if (!is.null(pattern) && grepl("^\\^?[-[:alnum:]_/]+\\$?$", pattern)) {
    search <- sub("\\$$", "", sub("^\\^", "", pattern))
  }
  re <- if (!is.null(pattern)) stringr::regex(pattern, ignore_case = TRUE)
  select <- function(page) {
    ids <- purrr::map_chr(page, "id")
    if (authors) {
      ids <- unique(sub("/.*", "", ids[grepl("/", ids, fixed = TRUE)]))
    }
    if (is.null(re)) return(ids)
    matches <- stringr::str_detect(ids, re)
    if (!authors) {
      matches <- matches | stringr::str_detect(sub("^[^/]+/", "", ids), re)
    }
    ids[matches]
  }
  values <- hf_hub_paginated_get(
    "https://huggingface.co/api/models",
    params = list(search = search, expand = "author"),
    limit = Inf, page_size = 1000L, map_page = select,
    error = "Failed to list models"
  )
  unique(as.character(values))
}
