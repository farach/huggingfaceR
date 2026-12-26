#' Model downloads on the Hugging Face Hub
#'
#' A snapshot of model metadata collected in 2022. Use
#' \code{\link{hf_search_models}()} to look up current models.
#'
#' @format A tibble with 55,524 rows and five columns.
#' \describe{
#'   \item{model}{Model identifier on the Hub.}
#'   \item{downloads}{Download count reported by the Hub when the data were collected.}
#'   \item{task}{Pipeline tag for the model's main task, or \code{NA} if unavailable.}
#'   \item{sha}{Git commit hash of the model repository revision.}
#'   \item{private}{Logical flag indicating whether the repository was private.}
#' }
#' @source The \href{https://huggingface.co/models}{Hugging Face Hub} models API.
#' @examples
#' head(models_with_downloads[c("model", "downloads", "task")])
"models_with_downloads"
