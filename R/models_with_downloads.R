#' Model downloads on the Hugging Face Hub
#'
#' A snapshot of model metadata collected in 2022. Use
#' \code{\link{hf_search_models}()} to look up current models.
#'
#' @details Each row represents one model ID. The snapshot includes models
#' without a task tag. Report how you handle those rows when calculating
#' shares by task. Downloads can include repeat activity by the same user.
#' The live search result calls the model identifier \code{model_id}.
#' @seealso \code{vignette("offline-models", package = "huggingfaceR")}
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
#' counts <- models_with_downloads$downloads
#' c(median = median(counts), mean = mean(counts))
#' sum(is.na(models_with_downloads$task))
"models_with_downloads"
