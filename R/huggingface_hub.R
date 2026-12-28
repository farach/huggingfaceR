#' List Model Authors on the Hub
#'
#' List authors of public models on the Hub. A plain search term can narrow
#' the request. Omitting the pattern or using a complex regular expression
#' can require scanning the entire model catalog.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
#' @returns A character vector of matching model authors.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_authors(pattern = "^distilbert$")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_authors <- function(pattern = NULL) {
  hf_list_model_ids(pattern, authors = TRUE)
}

#' List Dataset Tags Used by Models
#'
#' List dataset tags used by models on the Hub. For dataset repositories,
#' use \code{\link{hf_search_datasets}()}.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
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
#' Find language IDs by code or label. A language name can match more
#' than one ID. Inspect the result before choosing a filter.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
#' @returns A character vector of matching language tags.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_languages("^English$")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_languages <- function(pattern = NULL) {
  hf_list_model_tags("language", pattern)
}

#' List Libraries
#'
#' Find library IDs by name or label. Pass an ID to the
#' \code{library} argument of \code{\link{hf_search_models}()}.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
#' @returns A character vector of matching library IDs.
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
#' Find license IDs by name or label. Keep the \code{license:} prefix
#' when using the result as a model tag.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
#' @returns A character vector of matching license identifiers.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_licenses("^MIT$")
#' }
#' @seealso
#' \url{https://huggingface.co/docs/hub/searching-the-hub}
hf_list_licenses <- function(pattern = NULL) {
  hf_list_model_tags("license", pattern)
}

#' List Public Model IDs
#'
#' List public model IDs on the Hub. A plain search term can narrow the
#' request. Omitting the pattern or using a complex regular expression can
#' require scanning the entire catalog. For a limited number of results,
#' use \code{\link{hf_search_models}()}.
#'
#' This function queries public Hub metadata directly from R without Python.
#' @param pattern A case-insensitive regular expression, or \code{NULL} for
#'   all results. Use \code{^} and \code{$} to match a complete value.
#' @returns A tibble with a \code{model} column containing matching model IDs.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_models("^distilbert/distilbert-base-uncased$")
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
