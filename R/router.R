# Shared transport for the router's versioned APIs. These routes accept
# Hub IDs (including provider suffixes) directly, without a metadata lookup.
hf_router_url <- function(path, endpoint_url = NULL) {
  root <- sub("/+$", "", endpoint_url %||% "https://router.huggingface.co")
  if (!endsWith(root, "/v1")) root <- paste0(root, "/v1")
  paste0(root, "/", path)
}

hf_router_request <- function(path, token, endpoint_url = NULL, session_id = NULL) {
  token <- hf_get_token(token, required = TRUE)
  req <- httr2::request(hf_router_url(path, endpoint_url)) |>
    httr2::req_auth_bearer_token(token) |>
    hf_req_bill_to() |>
    hf_req_retry() |>
    httr2::req_error(body = hf_error_body())
  if (!is.null(session_id)) {
    pattern <- "^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$"
    if (!rlang::is_string(session_id) || !grepl(pattern, session_id, ignore.case = TRUE)) {
      stop("`session_id` must be a UUID.", call. = FALSE)
    }
    req <- httr2::req_headers(req, "X-HF-Session-Id" = session_id)
  }
  req
}

hf_router_body <- function(...) {
  fields <- list(...)
  if (any(!nzchar(names(fields))) || anyDuplicated(names(fields))) {
    stop("Supply each request parameter once, by name.", call. = FALSE)
  }
  fields[!vapply(fields, is.null, logical(1))]
}

hf_sse_next <- function(resp) {
  repeat {
    event <- httr2::resp_stream_sse(resp)
    if (is.null(event)) return(NULL)
    data <- paste(event$data, collapse = "\n")
    if (identical(data, "[DONE]")) return(NULL)
    if (!nzchar(data)) next
    value <- jsonlite::parse_json(data)
    if (!is.null(value$error) || (value$type %||% "") %in% c("error", "response.failed")) {
      err <- value$error %||% value$response$error
      msg <- if (is.list(err)) err$message else err
      stop(msg %||% value$message %||% "Router stream failed.", call. = FALSE)
    }
    return(value)
  }
}

hf_router_generate <- function(path, body, token, endpoint_url, session_id, stream, callback) {
  if (!rlang::is_bool(stream) || (!is.null(callback) && (!stream || !is.function(callback)))) {
    stop("Use `stream = TRUE` with a callback function.", call. = FALSE)
  }
  if (stream) body$stream <- TRUE
  req <- hf_router_request(path, token, endpoint_url, session_id) |>
    httr2::req_body_json(body)
  if (!stream) return(httr2::resp_body_json(httr2::req_perform(req)))

  resp <- httr2::req_perform_connection(req)
  on.exit(resp$body$close(), add = TRUE)
  events <- list()
  repeat {
    event <- hf_sse_next(resp)
    if (is.null(event)) break
    if (is.null(callback)) {
      events[[length(events) + 1L]] <- event
    } else {
      callback(event)
    }
  }
  if (!is.null(callback)) return(invisible(NULL))
  events
}


#' Call the Responses or Messages API
#'
#' Use the router's OpenAI-compatible Responses API (beta) or its
#' Anthropic-compatible Messages API. These functions preserve the native
#' payloads, including tool calls, content blocks and usage. No tools are run
#' locally. Tools such as remote MCP servers may be invoked by the service.
#'
#' @param input A string or an unnamed list of Responses input items, including
#'   messages, images or tool results.
#' @param messages An unnamed list of Messages API messages with role and
#'   content fields, or a string for one user turn.
#' @param instructions,system Optional instructions in the respective API format.
#' @param max_output_tokens Optional output budget for Responses.
#' @param max_tokens Required output budget for Messages, including thinking.
#' @param reasoning Optional Responses reasoning settings, for example
#'   `list(effort = "low")`.
#' @param stream Request server-sent events.
#' @param callback Optional function receiving each decoded event when streaming.
#' @param ... Additional named request fields in the selected API's format,
#'   such as tools, tool_choice, text, temperature or metadata.
#' @param endpoint_url Optional router base URL, with or without /v1.
#' @inheritParams hf_chat
#' @returns The decoded API object. With `stream = TRUE`, returns a list of
#'   events in order, or invisible NULL when a callback consumes them.
#' @seealso \url{https://huggingface.co/docs/inference-providers/guides/responses-api},
#'   \url{https://huggingface.co/docs/inference-providers/guides/messages-api}
#' @examples
#' \dontrun{
#' reply <- hf_responses("Give an example of a prime number.")
#' reply$output
#' hf_messages("Name a city in Peru.", stream = TRUE, callback = function(event) {
#'   if (identical(event$delta$type, "text_delta")) cat(event$delta$text)
#' })
#' }
#' @export
hf_responses <- function(input, model = hf_default_model("chat"), instructions = NULL,
                         max_output_tokens = NULL, reasoning = NULL, token = NULL,
                         stream = FALSE, callback = NULL, session_id = NULL,
                         endpoint_url = NULL, ...) {
  hf_check_router_input(input, "input")
  body <- hf_router_body(model = model, input = input, instructions = instructions,
                         max_output_tokens = max_output_tokens, reasoning = reasoning, ...)
  hf_router_generate("responses", body, token, endpoint_url, session_id, stream, callback)
}

#' @rdname hf_responses
#' @export
hf_messages <- function(messages, model = hf_default_model("chat"), system = NULL,
                        max_tokens = 1024L, token = NULL, stream = FALSE,
                        callback = NULL, session_id = NULL, endpoint_url = NULL, ...) {
  hf_check_router_input(messages, "messages")
  if (is.character(messages)) messages <- list(hf_user_message(messages))
  if (!rlang::is_integerish(max_tokens, n = 1L, finite = TRUE) || max_tokens < 1) {
    stop("`max_tokens` must be a positive integer.", call. = FALSE)
  }
  body <- hf_router_body(model = model, messages = messages, system = system,
                         max_tokens = max_tokens, ...)
  hf_router_generate("messages", body, token, endpoint_url, session_id, stream, callback)
}

hf_check_router_input <- function(x, name) {
  if (rlang::is_string(x) && nzchar(trimws(x))) return(invisible(NULL))
  if (is.list(x) && length(x) && is.null(names(x)) &&
      all(vapply(x, is.list, logical(1)))) return(invisible(NULL))
  stop("`", name, "` must be a string or an unnamed list of items.", call. = FALSE)
}


#' Ask a Decision Model for Probabilities
#'
#' Send several named questions about one text in a single System One call.
#'
#' @param state A single text to evaluate.
#' @param questions Named list of questions. Each has `instructions` and a
#'   `type` of `"noul"` (probability of yes), `"choice"` (named list of option
#'   descriptions in `criteria`) or `"score"` (ordered labels in `criteria`).
#' @param model Hub ID of a decision model, optionally with a provider suffix.
#' @param ... Additional named System One request fields.
#' @inheritParams hf_responses
#' @returns The decoded list with named `answers`, model and usage when supplied.
#' @seealso \url{https://huggingface.co/docs/inference-providers/guides/decision-models}
#' @examples
#' \dontrun{
#' result <- hf_decide("My shoes arrived two sizes too small.", list(
#'   exchange = list(type = "noul", instructions = "Is an exchange likely?")
#' ))
#' result$answers$exchange$noul
#' }
#' @export
hf_decide <- function(state, questions, model = hf_default_model("decide"),
                      token = NULL, endpoint_url = NULL, ...) {
  if (!rlang::is_string(state) || !nzchar(trimws(state))) {
    stop("`state` must be a non-empty string.", call. = FALSE)
  }
  if (!is.list(questions) || !length(questions) || !rlang::is_named(questions) ||
      anyDuplicated(names(questions))) {
    stop("Supply a named list of distinct `questions`.", call. = FALSE)
  }
  for (i in seq_along(questions)) {
    q <- questions[[i]]
    if (!is.list(q) || !rlang::is_string(q$type) ||
        !q$type %in% c("noul", "choice", "score") ||
        !rlang::is_string(q$instructions) || !nzchar(q$instructions)) {
      stop("Each question needs a supported `type` and `instructions`.", call. = FALSE)
    }
    if (q$type != "noul") {
      labels <- as.list(q$criteria)
      if (length(labels) < 2L || !all(vapply(labels, rlang::is_string, logical(1))) ||
          (q$type == "choice" && (!rlang::is_named(labels) || anyDuplicated(names(labels))))) {
        stop("Supply distinct named choices or ordered score labels in `criteria`.",
             call. = FALSE)
      }
      questions[[i]]$criteria <- if (q$type == "choice") labels else unname(labels)
    }
  }
  body <- hf_router_body(model = model, state = state, questions = questions, ...)
  hf_router_request("systemone", token, endpoint_url) |>
    httr2::req_body_json(body) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}
