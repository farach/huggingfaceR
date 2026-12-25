#' Segment an Image
#'
#' Request labels, scores and masks from a segmentation model.
#'
#' @inheritParams hf_classify_image
#' @param model Hub ID of a segmentation model.
#' @param subtask Optional `"instance"`, `"panoptic"` or `"semantic"` segmentation.
#' @param threshold,mask_threshold,overlap_mask_area_threshold Optional model
#'   thresholds for confidence, mask binarization or removing small regions.
#' @returns A tibble with image, label, score and a list of decoded mask bytes.
#' @examples
#' \dontrun{
#' parts <- hf_segment_image("park.png")
#' writeBin(parts$mask[[1]], "mask.png")
#' }
#' @export
hf_segment_image <- function(image, model = hf_default_model("segment_image"),
                             subtask = NULL, threshold = NULL, mask_threshold = NULL,
                             overlap_mask_area_threshold = NULL, token = NULL,
                             endpoint_url = NULL, content_type = NULL,
                             max_active = getOption("huggingfaceR.max_active", 1L)) {
  if (!is.null(subtask)) subtask <- match.arg(subtask, c("instance", "panoptic", "semantic"))
  params <- hf_router_body(subtask = subtask, threshold = threshold,
                           mask_threshold = mask_threshold,
                           overlap_mask_area_threshold = overlap_mask_area_threshold)
  hf_media_predictions(image, model, "image-segmentation", params,
                       token, endpoint_url, content_type, max_active)
}


#' Classify Audio with a Compatible Inference Endpoint
#'
#' The Hub defines this task but currently lists no public providers for it.
#' Supply the model and a dedicated task endpoint.
#'
#' @inheritParams hf_transcribe
#' @param model Hub ID of the deployed audio classification model.
#' @param top_k Optional maximum number of predictions per clip.
#' @param function_to_apply Score transformation, one of `"sigmoid"`,
#'   `"softmax"`, `"none"` or NULL for the model default.
#' @returns A tibble with audio, label and score.
#' @examples
#' \dontrun{
#' hf_classify_audio("clip.wav", model = "org/audio", top_k = 2L,
#'                   endpoint_url = "https://example.org")
#' }
#' @export
hf_classify_audio <- function(audio, model, top_k = NULL, function_to_apply = NULL,
                              token = NULL, endpoint_url = NULL, content_type = NULL,
                              max_active = getOption("huggingfaceR.max_active", 1L)) {
  if (!is.null(function_to_apply)) {
    function_to_apply <- match.arg(function_to_apply, c("sigmoid", "softmax", "none"))
  }
  params <- hf_router_body(top_k = top_k, function_to_apply = function_to_apply)
  hf_media_predictions(audio, model, "audio-classification", params,
                       token, endpoint_url, content_type, max_active)
}


# The Hub accepts raw bytes only when no model parameters are sent.
hf_media_predictions <- function(input, model, task, params, token, endpoint_url,
                                 content_type, max_active) {
  items <- hf_as_input_list(input)
  keep <- !vapply(items, hf_is_missing_media, logical(1))
  results <- if (!length(params)) {
    hf_binary_task_requests(model, items[keep], token, endpoint_url,
                            content_type, task = task, max_active = max_active)
  } else {
    encoded <- lapply(items[keep], function(x) {
      openssl::base64_encode(hf_media_input(x, content_type)$raw)
    })
    hf_task_requests(model, encoded, params, token, endpoint_url, task, max_active)
  }
  records <- hf_scatter(keep, results)
  fields <- list(label = function(x) hf_chr(x$label), score = function(x) hf_dbl(x$score))
  masks <- identical(task, "image-segmentation")
  labels <- hf_media_labels(items)
  inputs <- if (masks) list(image = labels) else list(audio = labels)
  if (masks) fields$mask <- function(x) hf_chr(x[["mask"]])
  result <- hf_record_rows(inputs, records, fields)
  if (masks) {
    result$mask <- lapply(result$mask, function(x) {
      if (!is.na(x)) openssl::base64_decode(x)
    })
  }
  result
}
