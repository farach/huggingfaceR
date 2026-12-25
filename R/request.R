# Splits a `"model-id:provider"` spec into a model ID and optional provider.
#
# The suffix may also be a router routing policy ("auto", "fastest", "cheapest",
# "preferred"). Policies are reported through `policy` and left out of `provider`
# because they are resolved by the router rather than naming a URL path segment.
hf_parse_model <- function(model) {
  if (length(model) != 1 || is.na(model) || !grepl(":", model, fixed = TRUE)) {
    return(list(model = model, provider = NULL, policy = NULL))
  }

  parts <- strsplit(model, ":", fixed = TRUE)[[1]]
  suffix <- parts[length(parts)]
  model_id <- paste(parts[-length(parts)], collapse = ":")

  if (suffix %in% hf_routing_policies()) {
    return(list(model = model_id, provider = NULL, policy = suffix))
  }

  list(model = model_id, provider = suffix, policy = NULL)
}


# Resolves the task-style inference URL for serverless/provider/endpoint routes.
hf_inference_url <- function(model, provider = NULL, endpoint_url = NULL) {
  if (!is.null(endpoint_url)) {
    return(sub("/$", "", endpoint_url))
  }

  provider <- provider %||% "hf-inference"
  paste0("https://router.huggingface.co/", provider, "/models/", model)
}


# Resolves the provider for a task request, honouring an explicit `:provider`
# suffix and otherwise confirming that hf-inference serves the model.
#
# Raises an actionable error when the Hub reports that hf-inference does not
# serve the model, rather than sending a request that cannot succeed.
hf_task_provider <- function(parsed, token = NULL, task = NULL) {
  provider <- hf_resolve_provider(
    model = parsed$model,
    provider = parsed$provider,
    token = token,
    task = task
  )

  if (is.null(provider)) {
    stop(
      hf_no_provider_message(
        parsed$model,
        task = task,
        providers = hf_live_providers(parsed$model, token = token, task = task)
      ),
      call. = FALSE
    )
  }

  provider
}


# Resolves the OpenAI-compatible chat-completions URL.
hf_chat_url <- function(endpoint_url = NULL) {
  hf_router_url("chat/completions", endpoint_url)
}


# Status codes that indicate transient failures worth retrying.
hf_is_transient <- function(resp) {
  httr2::resp_status(resp) %in% c(429L, 500L, 502L, 503L, 504L)
}


# Seconds the server asks a client to wait before retrying, or NA when it does
# not say. `Retry-After` wins. A Hub 429 instead gives the seconds left in its
# rate-limit window in the `RateLimit` header, e.g. `"api";r=0;t=105`.
hf_retry_after <- function(resp) {
  after <- suppressWarnings(httr2::resp_retry_after(resp))
  if (length(after) == 1L && is.finite(after)) {
    return(after)
  }

  header <- httr2::resp_header(resp, "RateLimit")
  if (!identical(httr2::resp_status(resp), 429L) || is.null(header)) {
    return(NA_real_)
  }
  reset <- regmatches(header, gregexpr("\\bt=[0-9]+", header))[[1]]
  if (length(reset) == 0L) NA_real_ else max(as.numeric(substring(reset, 3L)))
}


# Retries transient failures, waiting as long as the server asks.
hf_req_retry <- function(req, max_tries = 3L) {
  httr2::req_retry(
    req,
    max_tries = max_tries,
    is_transient = hf_is_transient,
    after = hf_retry_after
  )
}


hf_rate_limit_message <- function(hint = NULL) {
  paste0(
    "Hugging Face rate limit reached (HTTP 429). Limits reset every 5 ",
    "minutes, so wait and retry. Requests sent with a token get higher limits ",
    "than anonymous ones; see hf_set_token(). ", hint,
    "Details: https://huggingface.co/docs/hub/rate-limits"
  )
}


# Builds the JSON body used by task-style inference requests.
hf_inference_body <- function(inputs, parameters = NULL) {
  body <- list(inputs = inputs)
  parameters <- parameters[lengths(parameters) > 0L]
  if (length(parameters) > 0) {
    body$parameters <- parameters
  }
  body
}


# Builds the JSON body used by OpenAI-compatible chat-completions requests.
hf_chat_body <- function(model, messages, max_tokens = NULL, temperature = NULL,
                         ..., session_id = NULL) {
  body <- list(
    model = model,
    messages = messages,
    max_tokens = max_tokens,
    temperature = temperature,
    ...
  )
  body <- body[lengths(body) > 0L]
  if (is.character(body[["stop"]])) body$stop <- unname(as.list(body[["stop"]]))
  if (!is.null(session_id)) {
    attr(body, "session_id") <- session_id
  }
  body
}


# Builds an authenticated chat-completions request without performing it.
hf_build_chat_request <- function(body, token = NULL, endpoint_url = NULL) {
  session_id <- attr(body, "session_id", exact = TRUE)
  attr(body, "session_id") <- NULL
  hf_router_request("chat/completions", token, endpoint_url, session_id) |>
    httr2::req_body_json(body)
}


# Performs an OpenAI-compatible chat-completions request and parses JSON.
hf_perform_chat_request <- function(body, token = NULL, endpoint_url = NULL) {
  hf_build_chat_request(body, token = token, endpoint_url = endpoint_url) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


# Performs a streaming chat request and reassembles text deltas.
hf_perform_chat_stream <- function(body, callback = NULL, token = NULL,
                                   endpoint_url = NULL) {
  body$stream <- TRUE
  if (is.null(endpoint_url) && is.null(body$stream_options)) {
    body$stream_options <- list(include_usage = TRUE)
  }
  if (!is.null(callback) && !is.function(callback)) {
    stop("`callback` must be a function.", call. = FALSE)
  }
  req <- hf_build_chat_request(body, token = token, endpoint_url = endpoint_url)
  resp <- httr2::req_perform_connection(req)
  on.exit(resp$body$close(), add = TRUE)
  hf_collect_chat(function() hf_sse_next(resp), callback)
}


# Keep usage-only events and combine tool fragments by their zero-based index.
hf_collect_chat <- function(read_event, callback) {
  deltas <- character(128L)
  n <- 0L
  calls <- list()
  usage <- finish <- NULL
  repeat {
    parsed <- read_event()
    if (is.null(parsed)) break
    usage <- parsed$usage %||% usage
    if (!length(parsed$choices)) next

    choice <- parsed$choices[[1L]]
    finish <- choice$finish_reason %||% finish
    for (fragment in choice$delta$tool_calls) {
      key <- as.character(fragment$index %||% 0L)
      call <- calls[[key]]
      call$id <- fragment$id %||% call$id
      call$type <- fragment$type %||% call$type %||% "function"
      for (field in c("name", "arguments")) {
        piece <- fragment[["function"]][[field]]
        if (!is.null(piece)) {
          call[["function"]][[field]] <- paste0(call[["function"]][[field]] %||% "", piece)
        }
      }
      calls[[key]] <- call
    }

    delta <- choice$delta$content %||% ""
    if (nzchar(delta)) {
      n <- n + 1L
      if (n > length(deltas)) length(deltas) <- 2L * length(deltas)
      deltas[[n]] <- delta
      if (is.null(callback)) {
        cat(delta)
      } else {
        callback(delta)
      }
    }
  }

  if (length(calls)) calls <- unname(calls[order(as.integer(names(calls)))])
  content <- paste0(deltas[seq_len(n)], collapse = "")
  list(
    choices = list(list(message = list(role = "assistant", content = content,
                                      tool_calls = calls), finish_reason = finish)),
    usage = usage
  )
}


# Shared translator from Hugging Face error payloads to actionable messages.
hf_error_body <- function(model_id = NULL, task = NULL) {
  function(resp) {
    body <- tryCatch(
      httr2::resp_body_json(resp),
      error = function(e) list(error = httr2::resp_body_string(resp))
    )

    # Task APIs return {error: "string"}; chat completions return
    # {error: {message: "string"}}. Handle both shapes.
    err <- body$error
    error_msg <- if (is.list(err)) {
      err$message %||% "Unknown error"
    } else {
      err %||% body$message %||% body$reason %||% "Unknown error"
    }

    status <- httr2::resp_status(resp)

    # Only a 404 means "no such route for this model". Other statuses (for
    # example a 400 reporting an unsupported parameter) must not be reported as
    # a provider-availability problem.
    if (identical(status, 404L) && !is.null(model_id)) {
      hf_unroutable_message(model_id, task = task)
    } else if (identical(status, 402L) ||
               grepl("credit|quota|payment", error_msg, ignore.case = TRUE)) {
      paste0(
        "Hugging Face billing error: ", error_msg,
        " Check your credits and payment settings at ",
        "https://huggingface.co/settings/billing."
      )
    } else if (identical(status, 429L) ||
               grepl("rate limit", error_msg, ignore.case = TRUE)) {
      hf_rate_limit_message("If you send many requests at once, lower `max_active`. ")
    } else if (status %in% c(401L, 403L) ||
               grepl("invalid token|api token|authoriz|authenticat", error_msg, ignore.case = TRUE)) {
      paste0(
        "Invalid or missing API token. Set one with hf_set_token(). Inference ",
        "requires a token with the 'Make calls to Inference Providers' ",
        "permission: ",
        "https://huggingface.co/settings/tokens/new?ownUserPermissions=",
        "inference.serverless.write&tokenType=fineGrained"
      )
    } else {
      paste0("API error: ", error_msg)
    }
  }
}


# Builds a message naming the providers that actually serve a model, so a 404
# from the task API points somewhere useful.
hf_unroutable_message <- function(model_id, task = NULL) {
  providers <- tryCatch(
    hf_live_providers(model_id, task = task),
    error = function(e) character()
  )
  hf_no_provider_message(model_id, task = task, providers = providers)
}


# Adds the organization billing header when HF_BILL_TO is configured.
#
# Team and Enterprise accounts route usage to an organization by sending
# `X-HF-Bill-To`; without it, usage bills to the individual user.
hf_req_bill_to <- function(req, bill_to = NULL) {
  bill_to <- bill_to %||% Sys.getenv("HF_BILL_TO", unset = "")
  if (!nzchar(bill_to)) {
    return(req)
  }
  httr2::req_headers(req, "X-HF-Bill-To" = bill_to)
}


# Validates the number of per-input requests that may run at once.
hf_max_active <- function(max_active = NULL) {
  max_active <- max_active %||% 1L
  if (!is.numeric(max_active) || length(max_active) != 1L || is.na(max_active) ||
      max_active < 1 || max_active > .Machine$integer.max || max_active != trunc(max_active)) {
    stop("`max_active` must be a single whole number of at least 1.", call. = FALSE)
  }
  as.integer(max_active)
}


# Sends one request per item and returns the parsed results in input order.
#
# With `max_active = 1` each item goes through `perform_one()`, the single-request
# helper used before concurrency existed. Otherwise every request is built with
# `build_one()` and sent concurrently through hf_perform_batch(), which bounds
# retries. In both modes the first failing item, in input order, stops the call
# with its error, so return shapes do not depend on `max_active`.
#
# `on_result(index, value)`, when given, is called for each successful item
# before any error is signalled. Callers use it to save paid outputs, such as
# generated files, that would otherwise be lost when a later item fails.
hf_map_requests <- function(items, perform_one, build_one, parse,
                            max_active = 1L, on_result = NULL) {
  max_active <- hf_max_active(max_active)
  if (length(items) == 0L) {
    return(list())
  }
  if (max_active == 1L || length(items) == 1L) {
    return(lapply(seq_along(items), function(i) {
      value <- perform_one(items[[i]])
      if (!is.null(on_result)) on_result(i, value)
      value
    }))
  }

  reqs <- lapply(items, build_one)
  batch <- hf_perform_batch(
    reqs,
    input_indices = seq_along(reqs),
    max_active = max_active,
    progress = rlang::is_interactive()
  )
  values <- vector("list", length(items))
  for (i in which(!batch$.error)) {
    values[[i]] <- parse(batch$response[[i]])
    if (!is.null(on_result)) on_result(i, values[[i]])
  }
  failed <- which(batch$.error)
  if (length(failed) > 0L) {
    stop(batch$response[[failed[[1L]]]])
  }
  values
}


# Builds a task-style inference request without performing it.
hf_task_build <- function(model, inputs, parameters = NULL, token = NULL,
                          endpoint_url = NULL, task = NULL) {
  parsed <- hf_parse_model(model)
  token <- hf_get_token(token, required = FALSE)

  provider <- if (is.null(endpoint_url)) {
    hf_task_provider(parsed, token = token, task = task)
  } else {
    NULL
  }

  req <- httr2::request(hf_inference_url(parsed$model, provider, endpoint_url))
  if (!is.null(token)) {
    req <- httr2::req_auth_bearer_token(req, token)
  }

  req |>
    hf_req_bill_to() |>
    httr2::req_body_json(hf_inference_body(inputs, parameters)) |>
    hf_req_retry(max_tries = 3) |>
    httr2::req_error(body = hf_error_body(parsed$model, task = task))
}


# Shared request path for task-style inference wrappers.
hf_task_request <- function(model, inputs, parameters = NULL, token = NULL,
                            endpoint_url = NULL, task = NULL) {
  hf_task_build(
    model = model,
    inputs = inputs,
    parameters = parameters,
    token = token,
    endpoint_url = endpoint_url,
    task = task
  ) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


# Runs a task request for each element of `inputs`, optionally concurrently.
# The provider route, token, and request policies are resolved once and shared,
# so concurrent requests differ only in their JSON body.
hf_task_requests <- function(model, inputs, parameters = NULL, token = NULL,
                             endpoint_url = NULL, task = NULL,
                             max_active = 1L) {
  base <- NULL
  hf_map_requests(
    inputs,
    perform_one = function(input) {
      hf_task_request(
        model = model,
        inputs = input,
        parameters = parameters,
        token = token,
        endpoint_url = endpoint_url,
        task = task
      )
    },
    build_one = function(input) {
      if (is.null(base)) {
        base <<- hf_task_build(
          model = model,
          inputs = NULL,
          parameters = parameters,
          token = token,
          endpoint_url = endpoint_url,
          task = task
        )
      }
      hf_json_data(base, hf_inference_body(input, parameters))
    },
    parse = httr2::resp_body_json,
    max_active = max_active
  )
}


# Builds a task request that sends raw media bytes, without performing it.
hf_binary_task_build <- function(model, input, token = NULL,
                                 endpoint_url = NULL,
                                 content_type = NULL,
                                 query = NULL,
                                 task = NULL) {
  media <- hf_media_input(input, content_type = content_type)
  parsed <- hf_parse_model(model)
  token <- hf_get_token(token, required = FALSE)

  provider <- if (is.null(endpoint_url)) {
    hf_task_provider(parsed, token = token, task = task)
  } else {
    NULL
  }

  req <- httr2::request(hf_inference_url(parsed$model, provider, endpoint_url)) |>
    hf_req_bill_to() |>
    httr2::req_headers("Content-Type" = media$content_type) |>
    httr2::req_body_raw(media$raw) |>
    hf_req_retry(max_tries = 3) |>
    httr2::req_error(body = hf_error_body(parsed$model, task = task))

  if (!is.null(token)) {
    req <- httr2::req_auth_bearer_token(req, token)
  }
  query <- purrr::compact(query %||% list())
  if (length(query) > 0) {
    req <- do.call(httr2::req_url_query, c(list(req), query))
  }

  req
}


# Performs a task request with raw media bytes and parses JSON.
hf_binary_task_request <- function(model, input, token = NULL,
                                   endpoint_url = NULL,
                                   content_type = NULL,
                                   query = NULL,
                                   task = NULL) {
  hf_binary_task_build(
    model = model,
    input = input,
    token = token,
    endpoint_url = endpoint_url,
    content_type = content_type,
    query = query,
    task = task
  ) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


# Runs a media task request for each element of `inputs`, optionally
# concurrently. Media bytes are read while the requests are built.
hf_binary_task_requests <- function(model, inputs, token = NULL,
                                    endpoint_url = NULL,
                                    content_type = NULL,
                                    query = NULL,
                                    task = NULL,
                                    max_active = 1L) {
  hf_map_requests(
    inputs,
    perform_one = function(input) {
      hf_binary_task_request(
        model = model,
        input = input,
        token = token,
        endpoint_url = endpoint_url,
        content_type = content_type,
        query = query,
        task = task
      )
    },
    build_one = function(input) {
      hf_binary_task_build(
        model = model,
        input = input,
        token = token,
        endpoint_url = endpoint_url,
        content_type = content_type,
        query = query,
        task = task
      )
    },
    parse = httr2::resp_body_json,
    max_active = max_active
  )
}


# Performs a text-input task that returns binary data.
hf_binary_generation_request <- function(model, inputs, parameters = NULL,
                                         token = NULL, endpoint_url = NULL,
                                         task = NULL) {
  hf_task_build(
    model = model,
    inputs = inputs,
    parameters = parameters,
    token = token,
    endpoint_url = endpoint_url,
    task = task
  ) |>
    httr2::req_perform() |>
    hf_binary_response()
}


# Runs a binary-generation request for each element of `inputs`, optionally
# concurrently, sharing one resolved request template.
hf_binary_generation_requests <- function(model, inputs, parameters = NULL,
                                          token = NULL, endpoint_url = NULL,
                                          task = NULL, max_active = 1L,
                                          on_result = NULL) {
  base <- NULL
  hf_map_requests(
    inputs,
    perform_one = function(input) {
      hf_binary_generation_request(
        model = model,
        inputs = input,
        parameters = parameters,
        token = token,
        endpoint_url = endpoint_url,
        task = task
      )
    },
    build_one = function(input) {
      if (is.null(base)) {
        base <<- hf_task_build(
          model = model,
          inputs = NULL,
          parameters = parameters,
          token = token,
          endpoint_url = endpoint_url,
          task = task
        )
      }
      hf_json_data(base, hf_inference_body(input, parameters))
    },
    parse = hf_binary_response,
    max_active = max_active,
    on_result = on_result
  )
}


# Extracts raw bytes and a clean content type from a binary response.
hf_binary_response <- function(resp) {
  list(
    raw = httr2::resp_body_raw(resp),
    content_type = hf_clean_content_type(
      httr2::resp_header(resp, "content-type") %||% "application/octet-stream"
    )
  )
}


# Runs a chat-completions request for each body, optionally concurrently.
hf_chat_requests <- function(bodies, token = NULL, endpoint_url = NULL,
                             max_active = 1L) {
  template <- NULL
  session <- NULL
  hf_map_requests(
    bodies,
    perform_one = function(body) {
      hf_perform_chat_request(body, token = token, endpoint_url = endpoint_url)
    },
    build_one = function(body) {
      id <- attr(body, "session_id", exact = TRUE)
      if (is.null(template) || !identical(id, session)) {
        session <<- id
        template <<- hf_build_chat_request(body, token = token, endpoint_url = endpoint_url)
        return(template)
      }
      attr(body, "session_id") <- NULL
      hf_json_data(template, body)
    },
    parse = httr2::resp_body_json,
    max_active = max_active
  )
}
