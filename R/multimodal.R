#' Transcribe Audio
#'
#' Transcribe speech from an audio file, URL, or raw vector using automatic
#' speech recognition via the Hugging Face Inference Providers API.
#'
#' @md
#' @param audio Audio input: a local file path, URL, raw vector, or vector/list of
#'   paths/URLs.
#' @param return_timestamps Logical or character. Use `FALSE` for text only,
#'   `TRUE` for chunk timestamps, or a model-supported value such as `"word"`.
#' @param model Character string. Model ID from Hugging Face Hub. Default:
#'   "openai/whisper-large-v3-turbo".
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param content_type Character string or NULL. MIME type to use for raw audio
#'   inputs. Paths and URLs are inferred when possible.
#' @inheritParams hf_summarize
#' @param api Use `"router"` for multipart transcription or `"task"` for raw
#'   audio. Auto keeps the task API for the default Whisper model and dedicated
#'   endpoints, and uses the router for other hosted models or router options.
#' @param language Optional language code for router transcription.
#' @param ... Additional scalar multipart fields such as prompt or temperature.
#'
#' @returns A tibble with columns `audio`, `text` and `chunks`. With
#'   `api = "router"` and `return_timestamps = "word"`, each entry of
#'   `chunks` holds a list of words with `word`, `start` and `end` fields.
#'   Times are in seconds. The task API can omit the final end time.
#' @export
#' @seealso \url{https://huggingface.co/docs/inference-providers/tasks/automatic-speech-recognition}
#'
#' @examples
#' \dontrun{
#' hf_transcribe("interview.flac")
#' transcript <- hf_transcribe("interview.flac", return_timestamps = "word",
#'                             api = "router")
#' head(transcript$chunks[[1]], 3)
#' }
hf_transcribe <- function(audio,
                          return_timestamps = FALSE,
                          model = hf_default_model("transcribe"),
                          token = NULL,
                          endpoint_url = NULL,
                          content_type = NULL,
                          max_active = getOption("huggingfaceR.max_active", 1L),
                          ..., api = "auto", language = NULL) {
  audios <- hf_as_input_list(audio)
  if (length(audios) == 0) {
    return(tibble::tibble(audio = character(), text = character(), chunks = list()))
  }

  query <- if (isFALSE(return_timestamps)) {
    NULL
  } else {
    list(return_timestamps = if (isTRUE(return_timestamps)) "true" else return_timestamps)
  }

  keep <- !vapply(audios, hf_is_missing_media, logical(1))
  api <- match.arg(api, c("auto", "task", "router"))
  options <- hf_router_body(language = language, ...)
  router <- api == "router" || (api == "auto" && is.null(endpoint_url) &&
    (length(options) || (model != hf_default_model("transcribe") &&
                         !endsWith(model, ":hf-inference"))))
  if (!router && length(options)) stop("Use api = 'router' for multipart fields.", call. = FALSE)
  results <- hf_scatter(keep, if (router) {
    hf_transcribe_router(audios[keep], model, return_timestamps, options, token,
                         endpoint_url, content_type, max_active)
  } else {
    hf_binary_task_requests(
      model = model, inputs = audios[keep], token = token,
      endpoint_url = endpoint_url, content_type = content_type, query = query,
      task = "automatic-speech-recognition", max_active = max_active
    )
  })
  results <- lapply(results, function(result) if (is.list(result)) result else list())

  tibble::tibble(
    audio = hf_media_labels(audios),
    text = vapply(results, function(result) hf_chr(result$text), NA_character_),
    chunks = Map(
      function(result, sent) if (sent) result$chunks %||% list() else NULL,
      results,
      keep,
      USE.NAMES = FALSE
    )
  )
}


#' Convert Text to Speech
#'
#' Generate speech audio from text and write it to disk using a text-to-speech
#' model.
#'
#' Hosted speech uses the router's audio API. A dedicated endpoint keeps
#' the task API by default.
#'
#' @param text Character vector of text to synthesize.
#' @param voice Voice ID. Defaults to "af_heart" for hosted Kokoro.
#' @param api Use `"router"` for the versioned audio API or `"task"` for a
#'   task endpoint. Default `"auto"` chooses based on the endpoint.
#' @param output Character path(s) or NULL. When NULL, files are written to
#'   temporary paths with an extension inferred from the response content type.
#' @param model Character string. Model ID from Hugging Face Hub. Default:
#'   "hexgrad/Kokoro-82M".
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param overwrite Logical. If TRUE, overwrite existing output files.
#' @inheritParams hf_summarize
#' @param ... Generation options such as `response_format` and `speed`.
#'
#' @returns A tibble with columns: text, path, content_type, audio.
#' @export
#' @seealso \url{https://huggingface.co/tasks/text-to-speech}
#'
#' @examples
#' \dontrun{
#' hf_text_to_speech("Hello from R.")
#' }
hf_text_to_speech <- function(text,
                              output = NULL,
                              model = hf_default_model("text_to_speech"),
                              token = NULL,
                              endpoint_url = NULL,
                              overwrite = FALSE,
                              max_active = getOption("huggingfaceR.max_active", 1L),
                              ..., voice = NULL, api = "auto") {
  api <- match.arg(api, c("auto", "task", "router"))
  router <- api == "router" || (api == "auto" && is.null(endpoint_url) &&
                                !endsWith(model, ":hf-inference"))
  if (router && is.null(voice) &&
      identical(hf_parse_model(model)$model, "hexgrad/Kokoro-82M")) {
    voice <- "af_heart"
  }
  hf_generate_binary_outputs(
    inputs = text,
    input_name = "text",
    raw_name = "audio",
    output = output,
    default_ext = if (router) ".mp3" else ".wav",
    model = model,
    token = token,
    endpoint_url = endpoint_url,
    overwrite = overwrite,
    parameters = hf_router_body(voice = voice, ...),
    generate = if (router) hf_speech_requests else hf_binary_generation_requests,
    task = "text-to-speech",
    max_active = max_active
  )
}


#' Generate an Image from Text
#'
#' Generate an image from a prompt and write it to disk using a text-to-image
#' model via the Hugging Face Inference Providers API.
#'
#' @section Provider availability:
#' Append `:fal-ai` to a supported Hub model ID to use Fal AI via the
#' Hugging Face router. For example, use `"black-forest-labs/FLUX.1-schnell:fal-ai"`.
#' The default route uses the hf-inference task API.
#'
#' @param prompt Character vector of prompts.
#' @param output Character path(s) or NULL. When NULL, files are written to
#'   temporary paths with an extension inferred from the response content type.
#' @param seed Integer or NULL. Optional random seed for reproducibility when the
#'   provider/model supports it.
#' @param model Character string. Model ID from Hugging Face Hub. Default:
#'   "stabilityai/stable-diffusion-3-medium-diffusers". This is the model served
#'   for text-to-image by the `hf-inference` provider; it is gated, so accept the
#'   licence on the model page once before first use.
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param overwrite Logical. If TRUE, overwrite existing output files.
#' @inheritParams hf_summarize
#' @param ... Additional generation parameters passed to the model.
#'
#' @returns A tibble with columns: prompt, path, content_type, image.
#' @export
#' @seealso \url{https://huggingface.co/docs/inference-providers/tasks/text-to-image}
#'
#' @examples
#' \dontrun{
#' img <- hf_text_to_image("a small red cube on a white background", seed = 42)
#' img$path
#' }
hf_text_to_image <- function(prompt,
                             output = NULL,
                             seed = NULL,
                             model = hf_default_model("text_to_image"),
                             token = NULL,
                             endpoint_url = NULL,
                             overwrite = FALSE,
                             max_active = getOption("huggingfaceR.max_active", 1L),
                             ...) {
  hf_generate_binary_outputs(
    inputs = prompt,
    input_name = "prompt",
    raw_name = "image",
    output = output,
    default_ext = ".jpg",
    model = model,
    token = token,
    endpoint_url = endpoint_url,
    overwrite = overwrite,
    parameters = c(list(seed = seed), list(...)),
    generate = if (is.null(endpoint_url) && endsWith(model, ":fal-ai")) {
      hf_fal_requests
    } else {
      hf_binary_generation_requests
    },
    task = "text-to-image",
    max_active = max_active
  )
}


#' Classify Images
#'
#' Classify images using an image-classification model via the Hugging Face
#' Inference Providers API.
#'
#' @param image Image input: a local file path, URL, raw vector, or vector/list of
#'   paths/URLs.
#' @param top_k Integer. Maximum labels to return per image.
#' @param model Character string. Model ID from Hugging Face Hub. Default:
#'   "google/vit-base-patch16-224".
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param content_type Character string or NULL. MIME type to use for raw image
#'   inputs. Paths and URLs are inferred when possible.
#' @inheritParams hf_summarize
#' @param ... Additional arguments (currently unused).
#'
#' @returns A tibble with columns: image, label, score.
#' @export
#' @seealso \url{https://huggingface.co/docs/inference-providers/tasks/image-classification}
#'
#' @examples
#' \dontrun{
#' hf_classify_image("cat.png", top_k = 3)
#' }
hf_classify_image <- function(image,
                              top_k = 5L,
                              model = hf_default_model("classify_image"),
                              token = NULL,
                              endpoint_url = NULL,
                              content_type = NULL,
                              max_active = getOption("huggingfaceR.max_active", 1L),
                              ...) {
  images <- hf_as_input_list(image)
  if (length(images) == 0) {
    return(tibble::tibble(image = character(), label = character(), score = numeric()))
  }

  keep <- !vapply(images, hf_is_missing_media, logical(1))
  results <- hf_scatter(keep, hf_binary_task_requests(
    model = model,
    inputs = images[keep],
    token = token,
    endpoint_url = endpoint_url,
    content_type = content_type,
    task = "image-classification",
    max_active = max_active
  ))

  # Missing images keep one NA row. Images with no predictions add no rows.
  records <- Map(function(result, sent) {
    if (!sent) list(list()) else if (is.list(result)) utils::head(result, top_k) else list()
  }, results, keep, USE.NAMES = FALSE)

  hf_record_rows(
    inputs = list(image = hf_media_labels(images)),
    records = records,
    fields = list(
      label = function(r) hf_chr(r$label),
      score = function(r) hf_dbl(r$score)
    ),
    keep_empty = FALSE
  )
}


#' Caption Images
#'
#' Generate short image captions. This uses a vision-capable chat model by
#' default because the public `hf-inference` provider did not expose a broadly
#' available image-to-text captioning model during verification.
#'
#' @param image Image input: a local file path, URL, raw vector, or vector/list of
#'   paths/URLs.
#' @param prompt Prompt used to request the caption.
#' @param model Character string. Vision-capable chat model ID. Default:
#'   "google/gemma-3-4b-it".
#' @param max_tokens Integer. Maximum tokens to generate.
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @inheritParams hf_summarize
#' @param ... Additional arguments passed to \code{hf_describe_image()}.
#'
#' @returns A tibble with columns: image, caption.
#' @export
#' @seealso \code{\link{hf_describe_image}}
#'
#' @examples
#' \dontrun{
#' hf_caption_image("cat.png")
#' }
hf_caption_image <- function(image,
                             prompt = "Write a short, factual caption for this image.",
                             model = hf_default_model("caption_image"),
                             max_tokens = 80,
                             token = NULL,
                             endpoint_url = NULL,
                             max_active = getOption("huggingfaceR.max_active", 1L),
                             ...) {
  result <- hf_describe_image(
    image = image,
    prompt = prompt,
    model = model,
    max_tokens = max_tokens,
    token = token,
    endpoint_url = endpoint_url,
    max_active = max_active,
    ...
  )
  dplyr::rename(result, caption = "description")
}


#' Detect Objects in Images
#'
#' Detect objects and bounding boxes in images using an object-detection model
#' via the Hugging Face Inference Providers API.
#'
#' @param image Image input: a local file path, URL, raw vector, or vector/list of
#'   paths/URLs.
#' @param threshold Numeric or NULL. Optional minimum confidence score to keep.
#' @param model Character string. Model ID from Hugging Face Hub. Default:
#'   "facebook/detr-resnet-50".
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param content_type Character string or NULL. MIME type to use for raw image
#'   inputs. Paths and URLs are inferred when possible.
#' @inheritParams hf_summarize
#' @param ... Additional arguments (currently unused).
#'
#' @returns A tibble with columns: image, label, score, xmin, ymin, xmax, ymax.
#' @export
#' @seealso \url{https://huggingface.co/docs/inference-providers/tasks/object-detection}
#'
#' @examples
#' \dontrun{
#' boxes <- hf_detect_objects("cat.png", threshold = 0.5)
#' boxes
#' }
hf_detect_objects <- function(image,
                              threshold = NULL,
                              model = hf_default_model("detect_objects"),
                              token = NULL,
                              endpoint_url = NULL,
                              content_type = NULL,
                              max_active = getOption("huggingfaceR.max_active", 1L),
                              ...) {
  images <- hf_as_input_list(image)
  if (length(images) == 0) {
    return(hf_empty_object_detection())
  }

  keep <- !vapply(images, hf_is_missing_media, logical(1))
  results <- hf_scatter(keep, hf_binary_task_requests(
    model = model,
    inputs = images[keep],
    token = token,
    endpoint_url = endpoint_url,
    content_type = content_type,
    task = "object-detection",
    max_active = max_active
  ))

  # Missing images keep one NA row. Images with no detections add no rows.
  records <- Map(function(result, sent) {
    if (!sent) {
      return(list(list()))
    }
    if (!is.list(result)) {
      return(list())
    }
    if (!is.null(threshold)) {
      scores <- vapply(result, function(x) {
        score <- if (is.list(x)) hf_dbl(x$score) else NA_real_
        if (is.na(score)) 0 else score
      }, numeric(1))
      result <- result[scores >= threshold]
    }
    result
  }, results, keep, USE.NAMES = FALSE)

  box_field <- function(name) function(r) hf_dbl(r$box[[name]])
  hf_record_rows(
    inputs = list(image = hf_media_labels(images)),
    records = records,
    fields = list(
      label = function(r) hf_chr(r$label),
      score = function(r) hf_dbl(r$score),
      xmin = box_field("xmin"),
      ymin = box_field("ymin"),
      xmax = box_field("xmax"),
      ymax = box_field("ymax")
    ),
    keep_empty = FALSE
  )
}


hf_generate_binary_outputs <- function(inputs, input_name, raw_name, output,
                                       default_ext, model, token, endpoint_url,
                                       overwrite, parameters, task = NULL,
                                       max_active = 1L,
                                       generate = hf_binary_generation_requests) {
  if (length(inputs) == 0) {
    out <- tibble::tibble(
      path = character(),
      content_type = character()
    )
    out[[input_name]] <- character()
    out[[raw_name]] <- list()
    return(out[c(input_name, "path", "content_type", raw_name)])
  }
  if (!is.character(inputs)) {
    stop("`", input_name, "` must be a character vector.", call. = FALSE)
  }
  n <- length(inputs)
  hf_validate_output_paths(output, n)

  keep <- !is.na(inputs)
  # Explicit output paths are checked before any request so that a clash does
  # not cost a generation call.
  if (!is.null(output) && !isTRUE(overwrite)) {
    for (i in which(keep)) {
      path <- hf_output_path(output, i, n, "application/octet-stream", default_ext)
      if (file.exists(path)) {
        stop("Output file already exists: ", path, call. = FALSE)
      }
    }
  }

  paths <- rep(NA_character_, n)
  content_types <- rep(NA_character_, n)
  kept <- which(keep)
  # Each output is written as soon as it is generated, so a later failure does
  # not discard files that have already been paid for.
  write_one <- function(j, binary) {
    i <- kept[[j]]
    paths[[i]] <<- hf_write_binary_output(
      binary = binary,
      output = output,
      index = i,
      n = n,
      default_ext = default_ext,
      overwrite = overwrite
    )
    content_types[[i]] <<- binary$content_type
  }

  binaries <- hf_scatter(keep, generate(
    model = model,
    inputs = inputs[keep],
    parameters = parameters,
    token = token,
    endpoint_url = endpoint_url,
    task = task,
    max_active = max_active,
    on_result = write_one
  ))

  out <- tibble::tibble(
    input = inputs,
    path = paths,
    content_type = content_types,
    raw = lapply(binaries, function(binary) binary$raw)
  )
  names(out) <- c(input_name, "path", "content_type", raw_name)
  out
}


hf_as_input_list <- function(input) {
  if (is.raw(input)) list(input) else as.list(input)
}


hf_is_missing_media <- function(input) {
  is.character(input) && length(input) == 1L && is.na(input)
}


hf_media_label <- function(input) {
  if (is.raw(input)) "<raw>" else as.character(input)
}


hf_media_labels <- function(inputs) {
  vapply(inputs, hf_media_label, NA_character_, USE.NAMES = FALSE)
}


hf_media_input <- function(input, content_type = NULL) {
  if (is.character(input) && length(input) == 1L &&
      grepl("^https?://", input, ignore.case = TRUE)) {
    resp <- httr2::request(input) |>
      httr2::req_perform()
    return(list(
      raw = httr2::resp_body_raw(resp),
      content_type = content_type %||%
        hf_clean_content_type(httr2::resp_header(resp, "content-type") %||%
                                "application/octet-stream")
    ))
  }

  if (is.character(input) && length(input) == 1L) {
    if (!file.exists(input)) {
      stop("Media file not found: ", input, call. = FALSE)
    }
    return(list(
      raw = readBin(input, what = "raw", n = file.info(input)$size),
      content_type = content_type %||% hf_media_content_type(input)
    ))
  }

  if (is.raw(input)) {
    return(list(
      raw = input,
      content_type = content_type %||% "application/octet-stream"
    ))
  }

  stop("Media input must be a URL, local file path, or raw vector.", call. = FALSE)
}


hf_media_content_type <- function(path) {
  ext <- tolower(tools::file_ext(path))
  switch(ext,
    jpg = "image/jpeg",
    jpeg = "image/jpeg",
    png = "image/png",
    gif = "image/gif",
    webp = "image/webp",
    wav = "audio/wav",
    wave = "audio/wav",
    flac = "audio/flac",
    mp3 = "audio/mpeg",
    m4a = "audio/mp4",
    ogg = "audio/ogg",
    opus = "audio/ogg",
    "application/octet-stream"
  )
}


hf_clean_content_type <- function(content_type) {
  sub(";.*$", "", content_type)
}


hf_validate_output_paths <- function(output, n) {
  if (is.null(output)) {
    return(invisible(NULL))
  }
  if (!is.character(output) || length(output) != n || anyNA(output) ||
      any(!nzchar(output)) || anyDuplicated(output)) {
    stop("`output` must be NULL or one distinct path per input.", call. = FALSE)
  }
  invisible(NULL)
}


hf_output_path <- function(output, index, n, content_type, default_ext) {
  ext <- hf_extension_from_content_type(content_type) %||% default_ext
  if (is.null(output)) {
    return(tempfile(fileext = ext))
  }
  if (length(output) == 1L && n == 1L) {
    return(output)
  }
  output[[index]]
}


hf_write_binary_output <- function(binary, output, index, n, default_ext,
                                   overwrite) {
  path <- hf_output_path(output, index, n, binary$content_type, default_ext)
  if (file.exists(path) && !isTRUE(overwrite)) {
    stop("Output file already exists: ", path, call. = FALSE)
  }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeBin(binary$raw, path)
  normalizePath(path, winslash = "/", mustWork = FALSE)
}


hf_extension_from_content_type <- function(content_type) {
  switch(hf_clean_content_type(content_type),
    "image/jpeg" = ".jpg",
    "image/png" = ".png",
    "image/gif" = ".gif",
    "image/webp" = ".webp",
    "audio/wav" = ".wav",
    "audio/wave" = ".wav",
    "audio/x-wav" = ".wav",
    "audio/mpeg" = ".mp3",
    "audio/mp3" = ".mp3",
    "audio/aac" = ".aac",
    "audio/ogg" = ".ogg",
    "audio/opus" = ".opus",
    "video/mp4" = ".mp4",
    "video/webm" = ".webm",
    "audio/mp4" = ".m4a",
    "audio/flac" = ".flac",
    "audio/x-flac" = ".flac",
    NULL
  )
}


hf_empty_object_detection <- function() {
  tibble::tibble(
    image = character(),
    label = character(),
    score = numeric(),
    xmin = numeric(),
    ymin = numeric(),
    xmax = numeric(),
    ymax = numeric()
  )
}
