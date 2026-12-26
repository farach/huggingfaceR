# Endpoint management always uses Hugging Face's control plane. Inference
# requests go to the deployment URL, never to this API.
hf_ep_namespace <- function(namespace, token) {
  if (is.null(namespace)) namespace <- hf_whoami(token)$name
  if (!rlang::is_string(namespace) || !grepl("^[A-Za-z0-9][A-Za-z0-9_.-]*$", namespace)) {
    stop("Invalid endpoint `namespace`.", call. = FALSE)
  }
  namespace
}

hf_ep_name <- function(name) {
  if (!rlang::is_string(name) || !grepl("^[a-z0-9-]{1,32}$", name)) {
    stop("Use 1 to 32 lowercase letters, digits or hyphens for `name`.", call. = FALSE)
  }
  name
}

hf_ep_request <- function(namespace, token, name = NULL, action = NULL, method = "GET",
                          body = NULL, resource = "endpoint", cursor = NULL, timeout = 30) {
  path <- paste(c(resource, namespace, name, action), collapse = "/")
  req <- httr2::request(paste0("https://api.endpoints.huggingface.cloud/v2/", path)) |>
    httr2::req_auth_bearer_token(hf_get_token(token, required = TRUE)) |>
    httr2::req_timeout(timeout) |>
    httr2::req_error(body = function(resp) {
      if (httr2::resp_status(resp) %in% c(401L, 403L)) {
        return("Check your token's Inference Endpoints permissions and access to the namespace.")
      }
      hf_error_body()(resp)
    })
  if (!is.null(cursor)) req <- httr2::req_url_query(req, cursor = cursor)
  if (!is.null(body)) req <- httr2::req_body_json(req, body)
  # Avoid replaying paid operations. Polling has its own deadline.
  if (method == "GET" && missing(timeout)) req <- hf_req_retry(req)
  resp <- httr2::req_perform(httr2::req_method(req, method))
  if (method == "DELETE") return(invisible(TRUE))
  httr2::resp_body_json(resp)
}

# Return only selected metadata. Model environments, secrets and credentials
# must never leak into a printed tibble or be forwarded to an update.
hf_ep_rows <- function(items, namespace) {
  tibble::tibble(
    namespace = rep(namespace, length(items)),
    name = vapply(items, function(x) hf_chr(x$name), ""),
    state = vapply(items, function(x) hf_chr(x$status$state), ""),
    url = vapply(items, function(x) hf_chr(x$status$url), ""),
    model = vapply(items, function(x) hf_chr(x$model$repository), ""),
    task = vapply(items, function(x) hf_chr(x$model$task), ""),
    type = vapply(items, function(x) hf_chr(x$type), ""),
    region = vapply(items, function(x) hf_chr(x$compute$geoRegion), ""),
    instance_type = vapply(items, function(x) hf_chr(x$compute$instanceType), ""),
    instance_size = vapply(items, function(x) hf_chr(x$compute$instanceSize), ""),
    min_replica = vapply(items, function(x) as_int_or_na(x$compute$scaling$minReplica), 0L),
    max_replica = vapply(items, function(x) as_int_or_na(x$compute$scaling$maxReplica), 0L),
    scale_to_zero_timeout = vapply(items, function(x) {
      as_int_or_na(x$compute$scaling$scaleToZeroTimeout)
    }, 0L),
    ready_replica = vapply(items, function(x) as_int_or_na(x$status$readyReplica), 0L),
    created_at = vapply(items, function(x) hf_chr(x$status$createdAt), ""),
    message = vapply(items, function(x) hf_chr(x$status$errorMessage %||% x$status$message), "")
  )
}

#' Inspect Dedicated Inference Endpoints and Hardware
#'
#' List hardware prices and regional availability, list all deployments
#' in a namespace, or inspect an endpoint by name. These are read-only calls.
#' The endpoint URL is for inference, for example with [hf_embed()].
#'
#' @md
#' @param namespace User or organization that owns the endpoints. Defaults to
#'   the authenticated user, independently of `HF_BILL_TO`.
#' @param name Endpoint name within the namespace.
#' @param token Hugging Face token with Inference Endpoints access.
#' @returns `hf_endpoint_hardware()` returns a tibble with one row per
#'   instance and region, including `hourly_usd` per replica.
#'   `hf_list_endpoints()` and `hf_get_endpoint()` return tibbles with one
#'   row per deployment, including its state, URL, model and scaling settings.
#' @examples
#' \dontrun{
#' hf_endpoint_hardware()
#' hf_list_endpoints()
#' hf_get_endpoint("my-audio")
#' }
#' @export
hf_list_endpoints <- function(namespace = NULL, token = NULL) {
  namespace <- hf_ep_namespace(namespace, token)
  cursor <- NULL
  cursors <- character()
  pages <- list()
  repeat {
    page <- hf_ep_request(namespace, token, cursor = cursor)
    pages[[length(pages) + 1L]] <- hf_ep_rows(page$items, namespace)
    cursor <- page$nextCursor
    if (is.null(cursor) || identical(cursor, "")) break
    if (cursor %in% cursors) stop("Repeated endpoint pagination cursor.", call. = FALSE)
    cursors <- c(cursors, cursor)
  }
  dplyr::bind_rows(pages)
}

#' @rdname hf_list_endpoints
#' @export
hf_get_endpoint <- function(name, namespace = NULL, token = NULL) {
  name <- hf_ep_name(name)
  namespace <- hf_ep_namespace(namespace, token)
  hf_ep_rows(list(hf_ep_request(namespace, token, name)), namespace)
}

#' @rdname hf_list_endpoints
#' @export
hf_endpoint_hardware <- function(namespace = NULL, token = NULL) {
  namespace <- hf_ep_namespace(namespace, token)
  catalog <- hf_ep_request(namespace, token, resource = "compute")
  regions <- lapply(catalog$computes, function(x) x$geoRegions)
  items <- rep(catalog$computes, lengths(regions))
  areas <- unlist(regions, recursive = FALSE)
  tibble::tibble(
    instance_type = vapply(items, function(x) hf_chr(x$instanceType), ""),
    instance_size = vapply(items, function(x) hf_chr(x$instanceSize), ""),
    region = vapply(areas, function(x) hf_chr(x$geoRegionName), ""),
    availability = vapply(areas, function(x) hf_chr(x$computeStatus), ""),
    hourly_usd = vapply(items, function(x) hf_dbl(x$pricePerHour), 0),
    accelerator = vapply(items, function(x) hf_chr(x$accelerator), ""),
    memory_gb = vapply(items, function(x) hf_dbl(x$memoryGb), 0),
    gpu_memory_gb = vapply(items, function(x) hf_dbl(x$gpuMemoryGb), 0),
    deprecated = vapply(items, function(x) isTRUE(x$deprecated), FALSE),
    reserved = vapply(items, function(x) isTRUE(x$reserved), FALSE)
  )
}

hf_ep_number <- function(x, name, min, max = Inf, whole = FALSE) {
  if (!is.numeric(x) || length(x) != 1L || !is.finite(x) ||
      x < min || x > max || (whole && x != floor(x))) {
    stop("Invalid `", name, "`. Expected ", if (whole) "an integer" else "a number",
         " from ", min, " to ", max, ".", call. = FALSE)
  }
  if (whole) as.integer(x) else x
}

hf_ep_scaling <- function(min_replica, max_replica, scale_to_zero_timeout) {
  scaling <- list()
  if (!is.null(min_replica)) {
    scaling$minReplica <- hf_ep_number(min_replica, "min_replica", 0, .Machine$integer.max, TRUE)
  }
  if (!is.null(max_replica)) {
    scaling$maxReplica <- hf_ep_number(max_replica, "max_replica", 1, .Machine$integer.max, TRUE)
  }
  if (!is.null(min_replica) && !is.null(max_replica) && min_replica > max_replica) {
    stop("`min_replica` must not exceed `max_replica`.", call. = FALSE)
  }
  if (!is.null(scale_to_zero_timeout)) {
    if (!is.null(min_replica) && min_replica > 0) {
      stop("Scale to zero requires `min_replica = 0`.", call. = FALSE)
    }
    scaling$scaleToZeroTimeout <- hf_ep_number(
      scale_to_zero_timeout, "scale_to_zero_timeout", 15, 2880, TRUE
    )
  }
  if (!length(scaling)) stop("Supply at least one scaling setting.", call. = FALSE)
  scaling
}

#' Create or Resize a Dedicated Inference Endpoint
#'
#' Creating an endpoint can start billing immediately. Updating its scaling
#' can change the cost. Both operations are asynchronous. Use
#' [hf_wait_endpoint()] to wait for readiness or [hf_with_endpoint()] for a
#' temporary deployment. No management function uses `HF_BILL_TO`.
#'
#' @md
#' @inheritParams hf_list_endpoints
#' @param model Model repository ID on the Hub.
#' @param task Inference task, e.g. `"audio-classification"`.
#' @param instance_type,instance_size Hardware identifiers from [hf_endpoint_hardware()].
#' @param region Geographic region from the hardware catalog.
#' @param type Access level, one of `"private"` (default), `"authenticated"`
#'   or `"public"`. Authenticated access can include other Hugging Face users.
#' @param framework Model framework, usually `"pytorch"`.
#' @param revision Optional model commit SHA or branch.
#' @param image Optional named list specifying one serving engine, e.g.
#'   `list(tei = list(url = "ghcr.io/huggingface/text-embeddings-inference:89-1.10"))`.
#'   The default uses Hugging Face's Transformers container.
#' @param env Optional named list of strings for the server environment.
#'   Use only nonsecret values.
#' @param min_replica,max_replica Minimum and maximum replicas. Updates
#'   leave unspecified settings unchanged.
#' @param scale_to_zero_timeout Minutes of inactivity before scaling to zero
#'   (15 to 2880). Requires a minimum of zero replicas.
#' @param max_hourly_usd Optional guard on the quoted USD rate per replica
#'   times `max_replica` at creation. This does not limit total spending,
#'   future rate changes or subsequent updates.
#' @param confirm Set to `TRUE` to authorize a remote change.
#' @returns A one-row tibble with the endpoint's current state and settings.
#' @examples
#' \dontrun{
#' # Requires permission to manage Inference Endpoints. Compute is billed.
#' ep <- hf_create_endpoint(
#'   "my-audio", "superb/wav2vec2-base-superb-ks", "audio-classification",
#'   "intel-spr", "x4", max_hourly_usd = 0.14, confirm = TRUE
#' )
#' hf_update_endpoint(ep$name, scale_to_zero_timeout = 20L, confirm = TRUE)
#' hf_delete_endpoint(ep$name, confirm = TRUE)
#' }
#' @export
hf_create_endpoint <- function(name, model, task, instance_type, instance_size,
                               namespace = NULL, region = "us", type = "private",
                               framework = "pytorch", revision = NULL, image = NULL,
                               env = NULL, min_replica = 0L, max_replica = 1L,
                               scale_to_zero_timeout = if (min_replica == 0) 15L,
                               max_hourly_usd = NULL, token = NULL, confirm = FALSE) {
  hf_confirm_write(confirm, "create a billable endpoint")
  name <- hf_ep_name(name)
  fields <- list(model = model, task = task, instance_type = instance_type,
                 instance_size = instance_size, region = region, framework = framework,
                 type = type)
  if (!is.null(revision)) fields$revision <- revision
  for (key in names(fields)) {
    if (!rlang::is_string(fields[[key]]) || !nzchar(trimws(fields[[key]]))) {
      stop("Supply one nonempty string for `", key, "`.", call. = FALSE)
    }
  }
  if (!type %in% c("private", "authenticated", "public")) {
    stop("Invalid endpoint `type`.", call. = FALSE)
  }
  if (is.null(min_replica) || is.null(max_replica)) {
    stop("Supply both replica bounds for creation.", call. = FALSE)
  }
  scaling <- hf_ep_scaling(min_replica, max_replica, scale_to_zero_timeout)
  if (!is.null(max_hourly_usd)) hf_ep_number(max_hourly_usd, "max_hourly_usd", 0)
  if (is.null(image)) {
    # The API expects an empty JSON object for the default container.
    image <- list(huggingface = stats::setNames(list(), character()))
  }
  if (!is.list(image) || length(image) != 1L || !rlang::is_named(image) ||
      !is.list(image[[1L]])) {
    stop("Supply `image` as a named list with one engine configuration.", call. = FALSE)
  }
  if (!is.null(env) && (!is.list(env) || !rlang::is_named(env) ||
      anyDuplicated(names(env)) || !all(vapply(env, rlang::is_string, FALSE)))) {
    stop("Supply `env` as a named list of strings.", call. = FALSE)
  }

  namespace <- hf_ep_namespace(namespace, token)
  hw <- hf_endpoint_hardware(namespace, token)
  choice <- which(hw$instance_type == instance_type & hw$instance_size == instance_size &
                  hw$region == region & !hw$deprecated & !hw$reserved &
                  hw$availability %in% c("available", "low_availability"))
  if (length(choice) != 1L) {
    stop("No unique available on-demand instance. Check hf_endpoint_hardware().", call. = FALSE)
  }
  rate <- hw$hourly_usd[choice] * max_replica
  if (!is.null(max_hourly_usd) && (!is.finite(rate) || rate > max_hourly_usd)) {
    stop("Quoted hourly rate is unknown or exceeds `max_hourly_usd`.", call. = FALSE)
  }
  compute <- list(accelerator = hw$accelerator[choice], instanceType = instance_type,
                  instanceSize = instance_size, geoRegion = region, scaling = scaling)
  spec <- hf_router_body(repository = model, task = task, framework = framework,
                         revision = revision, image = image, env = env)
  body <- list(name = name, type = type, compute = compute, model = spec)
  result <- hf_ep_request(namespace, token, method = "POST", body = body)
  hf_ep_rows(list(result), namespace)
}

#' @rdname hf_create_endpoint
#' @export
hf_update_endpoint <- function(name, min_replica = NULL, max_replica = NULL,
                               scale_to_zero_timeout = NULL, namespace = NULL,
                               token = NULL, confirm = FALSE) {
  hf_confirm_write(confirm, "update endpoint scaling")
  name <- hf_ep_name(name)
  scaling <- hf_ep_scaling(min_replica, max_replica, scale_to_zero_timeout)
  namespace <- hf_ep_namespace(namespace, token)
  result <- hf_ep_request(namespace, token, name, method = "PUT",
                          body = list(compute = list(scaling = scaling)))
  hf_ep_rows(list(result), namespace)
}

#' Pause, Resume, Scale to Zero or Delete a Dedicated Endpoint
#'
#' A paused endpoint requires an explicit resume. A scaled-to-zero endpoint
#' can restart on the next inference request. Resuming starts billable
#' compute. Deleting permanently removes the configuration and logs.
#'
#' @md
#' @inheritParams hf_create_endpoint
#' @returns The current one-row endpoint tibble, or invisible `TRUE` after a
#'   successful delete request. Use [hf_wait_endpoint()] to verify completion.
#' @examples
#' \dontrun{
#' hf_pause_endpoint("my-audio", confirm = TRUE)
#' hf_wait_endpoint("my-audio", state = "paused")
#' hf_resume_endpoint("my-audio", confirm = TRUE)
#' hf_wait_endpoint("my-audio")
#' hf_scale_endpoint_to_zero("my-audio", confirm = TRUE)
#' hf_delete_endpoint("my-audio", confirm = TRUE)
#' hf_wait_endpoint("my-audio", state = "deleted")
#' }
#' @export
hf_pause_endpoint <- function(name, namespace = NULL, token = NULL, confirm = FALSE) {
  hf_ep_action(name, namespace, token, "pause", confirm)
}

#' @rdname hf_pause_endpoint
#' @export
hf_resume_endpoint <- function(name, namespace = NULL, token = NULL, confirm = FALSE) {
  hf_ep_action(name, namespace, token, "resume", confirm)
}

#' @rdname hf_pause_endpoint
#' @export
hf_scale_endpoint_to_zero <- function(name, namespace = NULL, token = NULL, confirm = FALSE) {
  hf_ep_action(name, namespace, token, "scale-to-zero", confirm)
}

hf_ep_action <- function(name, namespace, token, action, confirm) {
  hf_confirm_write(confirm, paste("request endpoint", action))
  name <- hf_ep_name(name)
  namespace <- hf_ep_namespace(namespace, token)
  result <- hf_ep_request(namespace, token, name, action, method = "POST")
  hf_ep_rows(list(result), namespace)
}

#' @rdname hf_pause_endpoint
#' @export
hf_delete_endpoint <- function(name, namespace = NULL, token = NULL, confirm = FALSE) {
  hf_confirm_write(confirm, "permanently delete an endpoint")
  name <- hf_ep_name(name)
  namespace <- hf_ep_namespace(namespace, token)
  hf_ep_request(namespace, token, name, method = "DELETE")
}

hf_ep_deadline_args <- function(timeout, poll_interval) {
  hf_ep_number(timeout, "timeout", 0.001)
  hf_ep_number(poll_interval, "poll_interval", 0.001)
}

#' Wait for a Dedicated Endpoint or Run a Temporary Deployment
#'
#' `hf_wait_endpoint()` polls the management API without sending inference
#' requests. A timeout stops waiting and leaves the deployment unchanged.
#' `hf_with_endpoint()` creates a new deployment, waits for it, calls `fn`
#' and requests deletion on exit, including on errors and interrupts. It
#' checks the creation time before inference and deletion to avoid using a
#' replacement. A cleanup failure signals an error, or a warning if another
#' error is already being propagated.
#' Check the dashboard after a process crash, network failure or cleanup error.
#'
#' @md
#' @inheritParams hf_create_endpoint
#' @param state Desired state, one of `"running"`, `"paused"`, `"scaledToZero"`
#'   or `"deleted"`. The last checks for HTTP 404 in the specified namespace.
#' @param timeout Maximum seconds to wait for the requested state. Does not
#'   limit callback execution time or cap charges.
#' @param poll_interval Seconds between status checks.
#' @param fn Function that takes the running endpoint tibble as its argument.
#' @param ... Deployment settings forwarded to [hf_create_endpoint()].
#' @returns The endpoint tibble when ready, invisible `TRUE` when absent, or
#'   the result of `fn` for a temporary endpoint.
#' @examples
#' \dontrun{
#' # Creates billable compute and deletes it when the function returns.
#' hf_with_endpoint(
#'   "temporary-audio", model = "superb/wav2vec2-base-superb-ks",
#'   task = "audio-classification", instance_type = "intel-spr",
#'   instance_size = "x4", max_hourly_usd = 0.14, confirm = TRUE,
#'   fn = function(ep) ep$state
#' )
#' }
#' @export
hf_wait_endpoint <- function(name, state = "running", namespace = NULL, timeout = 600,
                             poll_interval = 5, token = NULL) {
  name <- hf_ep_name(name)
  state <- match.arg(state, c("running", "paused", "scaledToZero", "deleted"))
  hf_ep_deadline_args(timeout, poll_interval)
  namespace <- hf_ep_namespace(namespace, token)
  # Subtract elapsed time first. Adding a tiny timeout to the process
  # clock can round it up enough to schedule another request.
  started <- proc.time()[["elapsed"]]
  time_left <- function() timeout - (proc.time()[["elapsed"]] - started)
  repeat {
    remaining <- time_left()
    # Leave at least one millisecond for HTTP timeout resolution.
    if (remaining <= 0.001) {
      stop("Timed out waiting for ", namespace, "/", name, " to be ", state,
           ". Check the deployment and its billing status.", call. = FALSE)
    }
    result <- tryCatch(
      hf_ep_request(namespace, token, name, timeout = min(remaining, 30)),
      httr2_http_404 = function(e) if (state == "deleted") TRUE else stop(e)
    )
    if (state == "deleted" && isTRUE(result)) return(invisible(TRUE))
    if (!is.list(result) || !rlang::is_string(result$status$state)) {
      stop("Missing endpoint state in the API response.", call. = FALSE)
    }
    ep <- hf_ep_rows(list(result), namespace)
    if (identical(ep$state, state)) return(ep)
    if (state != "deleted" && ep$state %in% c("failed", "updateFailed")) {
      stop("Endpoint ", name, " ", ep$state, ". ", ep$message, call. = FALSE)
    }
    Sys.sleep(max(0, min(poll_interval, time_left())))
  }
}

#' @rdname hf_wait_endpoint
#' @export
hf_with_endpoint <- function(name, fn, ..., namespace = NULL, timeout = 600,
                             poll_interval = 5, token = NULL, confirm = FALSE) {
  hf_confirm_write(confirm, "create and delete a temporary endpoint")
  name <- hf_ep_name(name)
  if (!is.function(fn)) stop("Supply a function for `fn`.", call. = FALSE)
  hf_ep_deadline_args(timeout, poll_interval)
  token <- hf_get_token(token, required = TRUE)
  namespace <- hf_ep_namespace(namespace, token)
  created <- hf_create_endpoint(name, ..., namespace = namespace, token = token, confirm = TRUE)

  # Never register deletion before a successful POST. A conflict means the
  # caller did not create the resource, even when the names match exactly.
  completed <- FALSE
  on.exit({
    tryCatch(
      hf_ep_cleanup(created, name, namespace, token),
      error = function(e) {
        msg <- paste0("Could not verify cleanup for ", namespace, "/", name,
                      ". Check the Endpoints dashboard immediately. ", conditionMessage(e))
        if (completed) stop(msg, call. = FALSE)
        warning(msg, call. = FALSE)
      }
    )
  }, add = TRUE)
  ep <- hf_wait_endpoint(name, namespace = namespace, timeout = timeout,
                         poll_interval = poll_interval, token = token)
  hf_ep_check_identity(created, ep)
  result <- fn(ep)
  completed <- TRUE
  result
}

hf_ep_check_identity <- function(created, current) {
  if (is.na(created$created_at) || !nzchar(created$created_at) ||
      !identical(current$created_at, created$created_at) ||
      !identical(current$name, created$name) || !identical(current$model, created$model)) {
    stop("The deployment identity changed or could not be verified.", call. = FALSE)
  }
}

hf_ep_cleanup <- function(created, name, namespace, token) {
  current <- tryCatch(hf_get_endpoint(name, namespace, token),
                      httr2_http_404 = function(e) NULL)
  if (is.null(current)) return(invisible(TRUE))
  hf_ep_check_identity(created, current)
  hf_delete_endpoint(name, namespace, token, confirm = TRUE)
  hf_wait_endpoint(name, "deleted", namespace, timeout = 30, poll_interval = 1, token = token)
}
