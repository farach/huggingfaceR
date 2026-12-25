# Local files go directly to libcurl so concurrent uploads do not copy every
# audio file into R memory. Raw and remote inputs need a named multipart file.
hf_transcribe_router <- function(inputs, model, timestamps, options, token,
                                 endpoint_url, content_type, max_active) {
  if (!length(inputs)) return(list())
  base <- hf_router_request("audio/transcriptions", token, endpoint_url)
  if (any(names(options) %in% c("file", "model", "timestamp_granularities[]")) ||
      any(lengths(options) != 1L)) {
    stop("Supply one scalar per optional transcription field.", call. = FALSE)
  }
  if (!isFALSE(timestamps)) {
    level <- if (isTRUE(timestamps)) "segment" else match.arg(timestamps, c("word", "segment"))
    options[["timestamp_granularities[]"]] <- level
    options$response_format <- "verbose_json"
  }
  if (!is.null(options$response_format) &&
      !options$response_format %in% c("json", "verbose_json")) {
    stop("Transcription requires a JSON response format.", call. = FALSE)
  }
  fields <- lapply(options, as.character)
  temp <- character()
  on.exit(unlink(temp), add = TRUE)
  build <- function(input) {
    if (is.character(input) && !grepl("^https?://", input, ignore.case = TRUE)) {
      if (!file.exists(input)) stop("Media file not found: ", input, call. = FALSE)
      type <- content_type %||% hf_media_content_type(input)
      path <- input
    } else {
      media <- hf_media_input(input, content_type)
      type <- media$content_type
      path <- tempfile(fileext = hf_extension_from_content_type(type) %||% ".bin")
      temp <<- c(temp, path)
      writeBin(media$raw, path)
    }
    httr2::req_body_multipart(base, model = model,
                               file = curl::form_file(path, type = type), !!!fields)
  }
  parse <- function(resp) {
    value <- httr2::resp_body_json(resp)
    value$chunks <- if (identical(timestamps, "word")) value$words else value$segments
    value
  }
  hf_map_requests(inputs, function(x) parse(httr2::req_perform(build(x))),
                  build, parse, max_active)
}

hf_speech_requests <- function(model, inputs, parameters, token, endpoint_url,
                               task, max_active, on_result) {
  if (!length(inputs)) return(list())
  body <- c(list(model = model), parameters)
  base <- hf_router_request("audio/speech", token, endpoint_url) |>
    httr2::req_body_json(body)
  build <- function(text) {
    body$input <- text
    hf_json_data(base, body)
  }
  hf_map_requests(inputs, function(x) hf_binary_response(httr2::req_perform(build(x))),
                  build, hf_binary_response, max_active, on_result)
}


#' Generate Video with Fal AI via the Hugging Face Router
#'
#' Submit one job per non-missing prompt and wait for each clip before
#' submitting the next. Video generation is billed by the provider. Submitted
#' jobs may continue running if the client stops waiting. The client does not
#' retry job submission.
#'
#' @inheritParams hf_text_to_image
#' @param model Hub ID with a live Fal AI text-to-video mapping.
#' @param ... Provider options, for example `num_frames` or `guidance_scale`.
#' @returns A tibble with prompt, path, content_type and video bytes.
#' @examples
#' \dontrun{
#' clip <- hf_text_to_video("A sailboat crossing a quiet lake", seed = 7)
#' clip$path
#' }
#' @export
hf_text_to_video <- function(prompt, output = NULL, seed = NULL,
                             model = hf_default_model("text_to_video"),
                             token = NULL, overwrite = FALSE, ...) {
  hf_generate_binary_outputs(
    prompt, "prompt", "video", output, ".mp4", model, token, NULL,
    overwrite, hf_router_body(seed = seed, ...), task = "text-to-video",
    generate = hf_fal_requests
  )
}

#' Edit an Image with Fal AI via the Hugging Face Router
#'
#' Apply one or more prompts to the same source image. Each non-missing prompt
#' submits a separate billed job. The client waits for each job in turn.
#'
#' @param image One image URL, local path or raw PNG vector.
#' @param model Hub ID with a live Fal AI image-to-image mapping.
#' @param ... Additional model options, for example `strength` or `image_size`.
#' @inheritParams hf_text_to_image
#' @returns A tibble with prompt, path, content_type and image bytes.
#' @examples
#' \dontrun{
#' hf_image_to_image("garden.png", "Show the garden in autumn.")
#' }
#' @export
hf_image_to_image <- function(image, prompt, output = NULL, seed = NULL,
                              model = hf_default_model("image_to_image"),
                              token = NULL, overwrite = FALSE, ...) {
  url <- hf_image_url(image)
  parameters <- hf_router_body(image_url = url, image_urls = list(url), seed = seed, ...)
  hf_generate_binary_outputs(
    prompt, "prompt", "image", output, ".jpg", model, token, NULL,
    overwrite, parameters, task = "image-to-image", generate = hf_fal_requests
  )
}

hf_fal_requests <- function(model, inputs, parameters, token, endpoint_url,
                            task, max_active, on_result) {
  if (!length(inputs)) return(list())
  spec <- hf_parse_model(model)
  if (!is.null(spec$policy) || !is.null(spec$provider) && spec$provider != "fal-ai") {
    stop("Use a Fal AI model for this route.", call. = FALSE)
  }
  token <- hf_get_token(token, required = TRUE)
  entries <- hf_fetch_provider_mapping(spec$model, token)
  matches <- Filter(function(x) {
    identical(x$provider, "fal-ai") && identical(x$status, "live") && identical(x$task, task)
  }, entries)
  if (!length(matches) || is.na(matches[[1L]]$provider_id)) {
    stop("No live Fal AI mapping for ", spec$model, " and ", task, ".", call. = FALSE)
  }
  video <- identical(task, "text-to-video")
  queued <- video || identical(task, "image-to-image")
  base <- hf_fal_request(matches[[1L]]$provider_id, token, queued)
  if (queued) base <- hf_req_single_attempt(base)
  parameters <- parameters[!vapply(parameters, is.null, logical(1))]
  if (!video && !is.null(parameters$width) && !is.null(parameters$height)) {
    parameters$image_size <- parameters[c("width", "height")]
    parameters$width <- parameters$height <- NULL
  }
  if (!is.null(parameters$num_images) && !isTRUE(parameters$num_images == 1L)) {
    stop("Supply one prompt per image.", call. = FALSE)
  }
  build <- function(prompt) {
    httr2::req_body_json(base, c(list(prompt = prompt), parameters))
  }
  parse <- function(resp) {
    value <- httr2::resp_body_json(resp)
    if (queued) value <- hf_fal_poll(value, token)
    asset <- if (video) value$video else value$images[[1L]]
    # Asset URLs point to a CDN. Never reuse the authenticated router request.
    url <- asset$url
    if (!rlang::is_string(url) ||
        !grepl("^https://([a-zA-Z0-9-]+[.])*fal[.]media/", url)) {
      stop("Missing or unexpected Fal media URL.", call. = FALSE)
    }
    httr2::request(url) |>
      hf_req_retry() |>
      httr2::req_perform() |>
      hf_binary_response()
  }
  hf_map_requests(inputs, function(x) parse(httr2::req_perform(build(x))),
                  build, parse, max_active, on_result)
}

hf_fal_request <- function(path, token, queue) {
  req <- httr2::request(paste0("https://router.huggingface.co/fal-ai/", path)) |>
    httr2::req_auth_bearer_token(token) |>
    hf_req_bill_to() |>
    hf_req_retry() |>
    httr2::req_error(body = hf_error_body())
  if (queue) req <- httr2::req_url_query(req, `_subdomain` = "queue")
  req
}

hf_fal_poll <- function(job, token) {
  path <- sub("^/", "", httr2::url_parse(job$response_url %||% "")$path)
  if (!rlang::is_string(job$request_id) || !endsWith(path, paste0("/requests/", job$request_id)) ||
      !grepl("^[a-zA-Z0-9_./-]+$", path) || grepl("..", path, fixed = TRUE)) {
    stop("Invalid Fal queue response.", call. = FALSE)
  }
  status <- job$status
  poll <- hf_fal_request(paste0(path, "/status"), token, TRUE)
  for (i in 0:300) {
    if (identical(status, "COMPLETED")) {
      return(hf_fal_request(path, token, TRUE) |>
               httr2::req_perform() |>
               httr2::resp_body_json())
    }
    if (!is.null(status) && !status %in% c("IN_QUEUE", "IN_PROGRESS")) {
      stop("Fal job ", job$request_id, " stopped with status ", status, call. = FALSE)
    }
    if (i == 300L) break
    hf_sleep(2)
    status <- httr2::resp_body_json(httr2::req_perform(poll))$status
  }
  stop("Polling limit reached for Fal job ", job$request_id, ".", call. = FALSE)
}
