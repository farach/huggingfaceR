#' Search Models on Hugging Face Hub
#'
#' Search for models using various filters. Returns a tibble of matching models.
#'
#' @param search Character string. Search query to filter models.
#' @param task Character string. Filter by task (e.g., "text-classification").
#' @param author Character string. Filter by model author/organization.
#' @param language Character string. Filter by language (e.g., "en").
#' @param library Character string. Filter by library (e.g., "pytorch", "transformers").
#' @param tags Character vector. Filter by tags.
#' @param inference_provider Character vector or NULL. Keep only models served
#'   by these Inference Providers (e.g., \code{"groq"} or
#'   \code{c("together", "fireworks-ai")}). Use \code{"all"} for models served
#'   by any provider. See \code{\link{hf_list_providers}()} for provider names.
#' @param gated Optional logical. Filter to gated or ungated repositories.
#' @param apps Vector of compatible apps, for example `c("ollama", "vllm")`.
#' @param trained_dataset Dataset IDs used in training.
#' @param num_parameters Parameter range in Hub syntax, e.g. `"min:1B,max:8B"`.
#' @param expand Optional vector of Hub fields such as `"trendingScore"` or
#'   `"inferenceProviderMapping"`. Returns the selected API fields with their
#'   native names and `id` instead of the standard summary columns.
#' @param sort Sort by "downloads", "likes", "created", "updated" or "trending_score".
#'   Default: "downloads".
#' @param direction Character string. Sort direction: "asc" or "desc". Default: "desc".
#' @param limit Integer. Maximum number of models to return. Default: 30.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A tibble with model information.
#' @export
#'
#' @examples
#' \dontrun{
#' # Search by task
#' hf_search_models(task = "text-classification", limit = 10)
#'
#' # Search by author
#' hf_search_models(author = "facebook", sort = "downloads")
#'
#' # Search with query
#' hf_search_models(search = "sentiment", task = "text-classification")
#'
#' # Text classification models that some Inference Provider serves
#' hf_search_models(task = "text-classification", inference_provider = "all")
#' }
hf_search_models <- function(search = NULL,
                             task = NULL,
                             author = NULL,
                             language = NULL,
                             library = NULL,
                             tags = NULL,
                             sort = "downloads",
                             direction = "desc",
                             limit = 30,
                             token = NULL,
                             inference_provider = NULL, gated = NULL, apps = NULL,
                             trained_dataset = NULL, num_parameters = NULL,
                             expand = NULL) {
  
  token <- hf_get_token(token, required = FALSE)
  
  params <- list(
    sort = hf_hub_sort(sort),
    gated = hf_hub_gated(gated),
    apps = apps, num_parameters = num_parameters, expand = expand,
    direction = if (direction == "desc") -1 else 1
  )
  
  if (!is.null(search)) params$search <- search
  if (!is.null(task)) params$pipeline_tag <- task
  if (!is.null(author)) params$author <- author
  params$filter <- c(language, library, tags, hf_tag("dataset", trained_dataset))
  if (!is.null(inference_provider)) {
    if (!is.character(inference_provider) || length(inference_provider) == 0L ||
        anyNA(inference_provider) || !all(nzchar(inference_provider))) {
      stop("`inference_provider` must be NULL or a character vector of provider names.",
           call. = FALSE)
    }
    params$inference_provider <- paste(inference_provider, collapse = ",")
  }
  
  models <- hf_hub_paginated_get(
    "https://huggingface.co/api/models",
    params = params,
    limit = limit,
    token = token,
    error = "Failed to search models"
  )
  
  if (!is.null(expand)) return(hf_rows_to_tibble(models))
  # Convert to tibble
  if (length(models) == 0) {
    return(tibble::tibble(
      model_id = character(),
      author = character(),
      task = character(),
      downloads = integer(),
      likes = integer(),
      tags = list(),
      library = character()
    ))
  }
  
  hf_bind_records(models, function(model) {
    list(
      model_id = model$id %||% NA_character_,
      author = model$author %||% NA_character_,
      task = model$pipeline_tag %||% NA_character_,
      downloads = model$downloads %||% 0L,
      likes = model$likes %||% 0L,
      tags = list(unlist(model$tags) %||% character(0)),
      library = model$library_name %||% NA_character_
    )
  })
}


#' Get Model Information
#'
#' Retrieve detailed information about a specific model.
#'
#' @param model_id Character string. The model ID (e.g., "bert-base-uncased").
#' @param revision Optional branch, tag or commit to inspect.
#' @param expand Optional vector of metadata fields to request, e.g.
#'   `c("inference", "inferenceProviderMapping")`.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A list with detailed model information.
#' @export
#'
#' @examples
#' \dontrun{
#' # Get model details
#' hf_model_info("sentence-transformers/all-MiniLM-L6-v2")
#' }
hf_model_info <- function(model_id, token = NULL, revision = NULL, expand = NULL) {
  
  token <- hf_get_token(token, required = FALSE)
  
  url <- paste0("https://huggingface.co/api/models/", model_id)
  if (!is.null(revision)) {
    url <- paste0(url, "/revision/", utils::URLencode(revision, reserved = TRUE))
  }
  hf_hub_get_json(url, list(expand = expand), token,
                  error = paste0("Failed to retrieve model '", model_id, "'"))
}


#' Check Inference API Availability
#'
#' Check whether a model supports the Hugging Face Serverless Inference API.
#' Not all models on the Hub are served by the Inference API. This function
#' queries model metadata to determine availability before you make inference
#' calls.
#'
#' @param model_id Character string. The model ID (e.g., "BAAI/bge-small-en-v1.5").
#' @param token Character string or NULL. API token for authentication.
#' @param quiet Logical. If TRUE, suppress console output and return result
#'   invisibly. Default: FALSE.
#'
#' @returns A list (invisibly if quiet = TRUE) with components:
#'   \item{model_id}{The model ID queried.}
#'   \item{available}{Logical. TRUE if the model is available on the Inference API.}
#'   \item{pipeline_tag}{The model's task type (e.g., "feature-extraction").}
#'   \item{inference_provider}{The inference provider, if available.}
#' @export
#'
#' @examples
#' \dontrun{
#' # Check if a model supports serverless inference
#' hf_check_inference("BAAI/bge-small-en-v1.5")
#'
#' # Use programmatically
#' result <- hf_check_inference("some-org/some-model", quiet = TRUE)
#' if (result$available) {
#'   embeddings <- hf_embed("hello", model = "some-org/some-model")
#' }
#' }
hf_check_inference <- function(model_id, token = NULL, quiet = FALSE) {

  token <- hf_get_token(token, required = FALSE)

  # Query the model metadata from the Hub API
  info <- tryCatch(
    hf_model_info(model_id, token = token,
                  expand = c("pipeline_tag", "inference", "inferenceProviderMapping")),
    error = function(e) NULL
  )

  if (is.null(info)) {
    result <- list(
      model_id = model_id,
      available = FALSE,
      pipeline_tag = NA_character_,
      inference_provider = NA_character_
    )
    if (!quiet) {
      cli::cli_alert_danger("Model {.val {model_id}} was not found on the Hub.")
    }
    return(if (quiet) invisible(result) else result)
  }

  pipeline_tag <- info$pipeline_tag %||% NA_character_

  mapping <- hf_normalize_provider_mapping(info[["inferenceProviderMapping"]])
  providers <- hf_provider_table(model_id, token, mapping)
  # Ignore providers whose status is missing.
  live_providers <- providers$provider[
    !is.na(providers$status) & providers$status == "live"
  ]
  live_providers <- live_providers[!is.na(live_providers)]

  inference_provider <- live_providers[1L]
  available <- length(live_providers) > 0L || identical(info[["inference"]], "warm")

  result <- list(
    model_id = model_id,
    available = available,
    pipeline_tag = pipeline_tag,
    inference_provider = inference_provider,
    providers = providers
  )

  if (!quiet) {
    if (available) {
      cli::cli_alert_success(
        "Model {.val {model_id}} is available on the Inference API (task: {.val {pipeline_tag}})."
      )
    } else {
      cli::cli_alert_warning(
        paste0(
          "Model {.val {model_id}} exists on the Hub (task: {.val {pipeline_tag}}) ",
          "but may not be available for serverless inference. ",
          "Check the model card at {.url https://huggingface.co/{model_id}} ",
          "for an Inference API widget."
        )
      )
    }
  }

  if (quiet) invisible(result) else result
}


#' List Available Tasks
#'
#' List all available task types on Hugging Face.
#'
#' @param pattern Character string or NULL. Optional regex pattern to filter tasks.
#'
#' @returns A character vector of task names.
#' @export
#'
#' @examples
#' \dontrun{
#' # List all tasks
#' hf_list_tasks()
#'
#' # Filter tasks
#' hf_list_tasks(pattern = "classification")
#' }
hf_list_tasks <- function(pattern = NULL) {
  
  # Common Hub pipeline tags and provider tasks.
  tasks <- c(
    "text-classification",
    "token-classification",
    "question-answering",
    "summarization",
    "translation",
    "text-generation",
    "text2text-generation",
    "fill-mask",
    "sentence-similarity",
    "feature-extraction",
    "zero-shot-classification",
    "conversational",
    "image-classification",
    "image-segmentation",
    "object-detection",
    "image-to-text",
    "image-text-to-text",
    "image-to-image",
    "image-to-video",
    "video-classification",
    "video-text-to-text",
    "text-to-video",
    "text-to-audio",
    "audio-to-audio",
    "audio-text-to-text",
    "document-question-answering",
    "zero-shot-image-classification",
    "zero-shot-object-detection",
    "depth-estimation",
    "mask-generation",
    "image-feature-extraction",
    "any-to-any",
    "text-to-image",
    "audio-classification",
    "automatic-speech-recognition",
    "text-to-speech",
    "table-question-answering",
    "visual-question-answering"
  )
  
  if (!is.null(pattern)) {
    tasks <- grep(pattern, tasks, value = TRUE, ignore.case = TRUE)
  }
  
  tasks
}


#' Search Datasets on Hugging Face Hub
#'
#' Search for datasets using various filters.
#'
#' @param search Character string. Search query to filter datasets.
#' @param task Character string. Filter by task.
#' @param language Character string. Filter by language.
#' @param size Hub size category, for example `"1K<n<10K"`.
#' @param author Dataset owner.
#' @param tags Additional Hub filters.
#' @param benchmark Optional benchmark name.
#' @param sort Sort by "downloads", "likes", "created", "updated" or "trending_score".
#'   Default: "downloads".
#' @inheritParams hf_search_models
#' @param limit Integer. Maximum number of datasets to return. Default: 30.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A tibble with dataset information.
#' @export
#'
#' @examples
#' \dontrun{
#' # Search datasets
#' hf_search_datasets(search = "sentiment", limit = 10)
#' }
hf_search_datasets <- function(search = NULL,
                               task = NULL,
                               language = NULL,
                               size = NULL,
                               sort = "downloads",
                               limit = 30,
                               token = NULL, author = NULL, gated = NULL,
                               tags = NULL, benchmark = NULL, expand = NULL) {
  
  token <- hf_get_token(token, required = FALSE)
  
  params <- list(
    sort = hf_hub_sort(sort), search = search, author = author,
    gated = hf_hub_gated(gated), expand = expand,
    filter = c(tags, hf_tag("task_categories", task), hf_tag("language", language),
               hf_tag("size_categories", size), hf_tag("benchmark", benchmark))
  )
  
  datasets <- hf_hub_paginated_get(
    "https://huggingface.co/api/datasets",
    params = params,
    limit = limit,
    token = token,
    error = "Failed to search datasets"
  )
  
  # Convert to tibble
  if (!is.null(expand)) return(hf_rows_to_tibble(datasets))
  if (length(datasets) == 0) {
    return(tibble::tibble(
      dataset_id = character(),
      author = character(),
      downloads = integer(),
      likes = integer(),
      tags = list()
    ))
  }
  
  hf_bind_records(datasets, function(dataset) {
    list(
      dataset_id = dataset$id %||% NA_character_,
      author = dataset$author %||% NA_character_,
      downloads = dataset$downloads %||% 0L,
      likes = dataset$likes %||% 0L,
      tags = list(unlist(dataset$tags) %||% character(0))
    )
  })
}


#' Search Spaces on Hugging Face Hub
#'
#' Search hosted Spaces and return one row per result.
#'
#' @param search Character string or NULL. Search query.
#' @param author Character string or NULL. Filter by owner.
#' @param sort Character string. Sort field passed to the Hub API.
#' @param direction Character string. Sort direction: "asc" or "desc".
#' @param limit Integer. Maximum number of Spaces to return.
#' @param models,datasets Hub IDs linked to a Space.
#' @param tags Space filters, such as `"gradio"`.
#' @inheritParams hf_search_models
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A tibble with Space metadata.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_search_spaces(search = "chat", limit = 10)
#' }
hf_search_spaces <- function(search = NULL,
                             author = NULL,
                             sort = "likes",
                             direction = "desc",
                             limit = 30,
                             token = NULL, models = NULL, datasets = NULL,
                             tags = NULL, expand = NULL) {
  token <- hf_get_token(token, required = FALSE)
  params <- list(sort = hf_hub_sort(sort), direction = if (direction == "desc") -1 else 1,
                 models = models, datasets = datasets, filter = tags, expand = expand)
  if (!is.null(search)) params$search <- search
  if (!is.null(author)) params$author <- author

  spaces <- hf_hub_paginated_get(
    "https://huggingface.co/api/spaces",
    params = params,
    limit = limit,
    token = token,
    error = "Failed to search Spaces"
  )

  if (!is.null(expand)) return(hf_rows_to_tibble(spaces))
  if (length(spaces) == 0) {
    return(tibble::tibble(
      space_id = character(),
      author = character(),
      sdk = character(),
      likes = integer(),
      last_modified = character(),
      tags = list()
    ))
  }

  hf_bind_records(spaces, function(space) {
    list(
      space_id = space$id %||% NA_character_,
      author = sub("/.*$", "", space$id %||% NA_character_),
      sdk = space$sdk %||% NA_character_,
      likes = space$likes %||% 0L,
      last_modified = space$lastModified %||% NA_character_,
      tags = list(unlist(space$tags) %||% character(0))
    )
  })
}


#' Search Papers on Hugging Face
#'
#' Search papers indexed by Hugging Face.
#'
#' @param search Character string or NULL. Search query.
#' @param limit Integer. Maximum number of papers to return.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A tibble with paper metadata.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_search_papers("transformers", limit = 10)
#' }
hf_search_papers <- function(search = NULL, limit = 30, token = NULL) {
  token <- hf_get_token(token, required = FALSE)
  params <- list()
  url <- "https://huggingface.co/api/papers"
  if (!is.null(search)) {
    params$q <- search
    url <- paste0(url, "/search")
  }
  papers <- hf_hub_paginated_get(
    url,
    params = params,
    limit = limit,
    token = token,
    error = "Failed to search papers"
  )

  if (length(papers) == 0) {
    return(tibble::tibble(
      paper_id = character(),
      title = character(),
      upvotes = integer(),
      published_at = character(),
      authors = list(),
      url = character()
    ))
  }

  hf_bind_records(papers, function(paper) {
    paper <- paper[["paper"]] %||% paper
    list(
      paper_id = paper$id %||% NA_character_,
      title = paper$title %||% NA_character_,
      upvotes = paper$upvotes %||% 0L,
      published_at = paper$publishedAt %||% NA_character_,
      authors = list(vapply(paper$authors %||% list(), function(author) {
        author$name %||% NA_character_
      }, character(1))),
      url = paste0("https://huggingface.co/papers/", paper$id %||% "")
    )
  })
}


#' List Files in a Hub Repository
#'
#' List files and directories in a model, dataset, or Space repository.
#'
#' @param repo_id Character string. Repository ID, e.g. "BAAI/bge-small-en-v1.5".
#' @param repo_type Character string. One of "model", "dataset", or "space".
#' @param revision Character string. Git revision, branch, or tag. Default:
#'   "main".
#' @param recursive Logical. If TRUE, list files recursively.
#' @param path Optional subdirectory within the repository.
#' @param limit Maximum number of entries to return across pages. Defaults to all.
#' @param token Character string or NULL. API token for private repositories.
#'
#' @returns A tibble with columns: path, type, size, oid.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_list_repo_files("BAAI/bge-small-en-v1.5")
#' }
hf_list_repo_files <- function(repo_id,
                               repo_type = "model",
                               revision = "main",
                               recursive = TRUE,
                               token = NULL, path = NULL, limit = Inf) {
  repo_type <- hf_match_repo_type(repo_type)
  token <- hf_get_token(token, required = FALSE)

  url <- paste0(hf_repo_api_url(repo_type, repo_id, "tree"), "/",
                utils::URLencode(revision, reserved = TRUE))
  if (!is.null(path)) url <- paste0(url, "/", hf_file_path(path))
  params <- list(recursive = if (isTRUE(recursive)) "true" else "false")
  files <- hf_hub_paginated_get(url, params, limit, token, page_size = 1000L,
                               error = paste0("Failed to list files for repo '", repo_id, "'"))

  if (length(files) == 0) {
    return(tibble::tibble(
      path = character(),
      type = character(),
      size = integer(),
      oid = character()
    ))
  }

  hf_bind_records(files, function(file) {
    list(
      path = file$path %||% NA_character_,
      type = file$type %||% NA_character_,
      size = file$size %||% NA_integer_,
      oid = file$oid %||% NA_character_
    )
  })
}


#' Download a File from the Hub
#'
#' Download a single file from a model, dataset, or Space repository.
#'
#' @param repo_id Character string. Repository ID.
#' @param filename Character string. Path to the file inside the repository.
#' @param repo_type Character string. One of "model", "dataset", or "space".
#' @param revision Character string. Git revision, branch, or tag.
#' @param dest Character path or NULL. If NULL, writes to a temporary file. If an
#'   existing directory, the repository filename basename is used inside it.
#' @param token Character string or NULL. API token for private repositories.
#' @param overwrite Logical. If TRUE, overwrite an existing destination file.
#'
#' @returns The downloaded file path.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_hub_download("BAAI/bge-small-en-v1.5", "README.md")
#' }
hf_hub_download <- function(repo_id,
                            filename,
                            repo_type = "model",
                            revision = "main",
                            dest = NULL,
                            token = NULL,
                            overwrite = FALSE) {
  repo_type <- hf_match_repo_type(repo_type)
  token <- hf_get_token(token, required = FALSE)
  url <- hf_repo_resolve_url(repo_type, repo_id, revision, filename)
  path <- hf_download_dest(filename, dest)

  if (file.exists(path) && !isTRUE(overwrite)) {
    stop("Destination file already exists: ", path, call. = FALSE)
  }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)

  req <- httr2::request(url) |>
    hf_req_retry() |>
    httr2::req_error(body = function(resp) {
      paste0("Failed to download '", filename, "' from repo '", repo_id, "'.")
    })
  if (!is.null(token)) {
    req <- httr2::req_auth_bearer_token(req, token)
  }

  httr2::req_perform(req, path = path)
  normalizePath(path, winslash = "/", mustWork = FALSE)
}


#' List Inference Providers for a Model
#'
#' Query Hugging Face for provider availability, pricing, latency, and
#' capabilities. Coverage is assembled from two sources: the Hub's
#' `inferenceProviderMapping`, which covers every model and task, and the router
#' catalogue, which adds pricing and performance metrics for chat-completion
#' models. Models served by no provider return an empty tibble.
#'
#' @param model_id Character string. Model ID.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns A tibble with one row per provider, including a `task` column naming
#'   the task each provider serves.
#' @details
#' The Hub provider mapping is cached for the current R session (successful
#' lookups for 15 minutes). Call \code{\link{hf_clear_provider_cache}()} first if you need a
#' freshly fetched result.
#' @export
#'
#' @examples
#' \dontrun{
#' # Chat model: includes pricing and latency
#' hf_list_providers("meta-llama/Llama-3.1-8B-Instruct")
#'
#' # Task model: covered via the Hub provider mapping
#' hf_list_providers("BAAI/bge-small-en-v1.5")
#' }
hf_list_providers <- function(model_id, token = NULL) {
  token <- hf_get_token(token, required = FALSE)

  mapping <- hf_fetch_provider_mapping(model_id, token = token)
  hf_provider_table(model_id, token, mapping)
}


hf_provider_table <- function(model_id, token, mapping) {
  # The router catalogue only covers chat. A known task-only model needs
  # neither a second metadata lookup nor a predictable 404.
  chat <- !length(mapping) || any(vapply(mapping, function(x) {
    is.na(x$task) || x$task %in% c("conversational", "text-generation", "image-text-to-text")
  }, logical(1)))
  router <- if (chat) {
    tryCatch(hf_router_models(model_id, token), error = function(e) hf_empty_providers())
  } else {
    hf_empty_providers()
  }
  if (!length(mapping)) return(router)

  base <- hf_bind_records(mapping, function(entry) {
    list(model_id = model_id, provider = entry$provider,
         status = entry$status, task = entry$task)
  })
  # The Hub and router can update at different times. Keep router-only rows.
  extra <- router[!router$provider %in% base$provider, ]
  metrics <- router[match(base$provider, router$provider), setdiff(names(router), names(base))]
  dplyr::bind_rows(dplyr::bind_cols(base, metrics), extra)
}


#' Browse Chat Models and Compare Providers
#'
#' Fetch all chat models in one request, or inspect one model. Each row is a
#' model and provider pair. Optional metrics include tokens per second,
#' first-token latency in milliseconds, daily uptime percent, and prices in
#' USD per million tokens. Missing scalar measurements are NA. List columns
#' retain supported parameters, input and output modalities, and model
#' reasoning settings including supported efforts when available.
#'
#' @param model_id Optional Hub ID without a routing suffix.
#' @param token Optional Hugging Face token.
#' @returns A tibble of provider capabilities and metrics.
#' @seealso \code{\link{hf_list_providers}()}, \url{https://huggingface.co/docs/inference-providers/hub-api}
#' @examples
#' \dontrun{
#' models <- hf_router_models()
#' subset(models, status == "live" & supports_tools & context_length >= 32000)
#' }
#' @export
hf_router_models <- function(model_id = NULL, token = NULL) {
  url <- hf_router_url("models")
  if (!is.null(model_id)) url <- paste0(url, "/", model_id)
  body <- hf_hub_get_json(url, token = hf_get_token(token), error = "Router catalogue unavailable")
  data <- body[["data"]] %||% body
  models <- if (!is.null(data[["providers"]]) || !is.null(data[["id"]])) list(data) else data
  rows <- lapply(models, function(m) {
    lapply(m$providers, function(p) {
      price <- p[["pricing"]]
      list(
        model_id = m$id %||% model_id %||% NA_character_,
        provider = p[["provider"]] %||% NA_character_,
        status = p$status %||% NA_character_,
        task = "conversational",
        context_length = p$context_length %||% NA_integer_,
        input_price = price[["input"]] %||% NA_real_,
        output_price = price[["output"]] %||% NA_real_,
        is_free = p$is_free %||% NA,
        supports_tools = p$supports_tools %||% NA,
        supports_structured_output = p$supports_structured_output %||% NA,
        first_token_latency_ms = p$first_token_latency_ms %||% NA_real_,
        throughput = p$throughput %||% NA_real_,
        is_model_author = p$is_model_author %||% NA,
        provider_name = p$provider_name %||% NA_character_,
        max_completion_tokens = p$max_completion_tokens %||% NA_integer_,
        cache_read_price = price$input_cache_read %||% NA_real_,
        cache_write_price = price$input_cache_write %||% NA_real_,
        quantization = p$quantization %||% NA_character_,
        uptime_last_day_percent = p$uptime_last_day_percent %||% NA_real_,
        supported_parameters = list(unlist(p$supported_parameters, use.names = FALSE)),
        input_modalities = list(unlist(m$architecture$input_modalities, use.names = FALSE)),
        output_modalities = list(unlist(m$architecture$output_modalities, use.names = FALSE)),
        reasoning = list(m$reasoning)
      )
    })
  })
  rows <- unlist(rows, recursive = FALSE, use.names = FALSE)
  if (!length(rows)) return(hf_empty_providers())
  hf_bind_records(rows, identity)
}


#' Create a Hub Repository
#'
#' Create a model, dataset, or Space repository. This is a write operation and
#' requires an API token with write scope plus `confirm = TRUE`.
#'
#' @param repo_id Character string. Repository name or "namespace/name".
#' @param repo_type Character string. One of "model", "dataset", or "space".
#' @param private Logical. Whether to create a private repository.
#' @param exist_ok Logical. If TRUE, do not fail when the repo already exists.
#' @param token Character string or NULL. API token with write scope.
#' @param confirm Logical. Must be TRUE to perform the write operation.
#'
#' @returns The parsed Hub API response.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_create_repo("my-dataset", repo_type = "dataset", private = TRUE, confirm = TRUE)
#' }
hf_create_repo <- function(repo_id,
                           repo_type = "model",
                           private = FALSE,
                           exist_ok = FALSE,
                           token = NULL,
                           confirm = FALSE) {
  hf_confirm_write(confirm, "create a Hub repository")
  repo_type <- hf_match_repo_type(repo_type)
  token <- hf_get_token(token, required = TRUE)
  parts <- hf_split_repo_id(repo_id)

  body <- purrr::compact(list(
    name = parts$name,
    organization = parts$namespace,
    type = repo_type,
    private = private,
    exist_ok = exist_ok
  ))

  httr2::request("https://huggingface.co/api/repos/create") |>
    httr2::req_auth_bearer_token(token) |>
    httr2::req_body_json(body) |>
    httr2::req_error(body = function(resp) {
      body <- tryCatch(httr2::resp_body_json(resp), error = function(e) list())
      paste0("Failed to create repo '", repo_id, "': ", body$error %||% "Unknown error")
    }) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


#' Upload a File to a Hub Repository
#'
#' Upload a local file into a model, dataset, or Space repository. This is a
#' write operation and requires an API token with write scope plus
#' `confirm = TRUE`.
#'
#' @param path Local file path to upload.
#' @param repo_id Character string. Repository ID.
#' @param path_in_repo Character string or NULL. Destination path in the repo.
#'   Defaults to `basename(path)`.
#' @param repo_type Character string. One of "model", "dataset", or "space".
#' @param commit_message Optional commit summary.
#' @param revision Target branch. Defaults to main.
#' @param token Character string or NULL. API token with write scope.
#' @param overwrite Logical. If FALSE, error when `path_in_repo` already exists.
#' @param confirm Logical. Must be TRUE to perform the write operation.
#'
#' @returns The parsed Hub commit response. Supports regular files and Git LFS
#'   basic transfers. Use the Hugging Face CLI for multipart or Xet-only uploads.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_upload_file("results.csv", "me/my-dataset", repo_type = "dataset", confirm = TRUE)
#' }
hf_upload_file <- function(path,
                           repo_id,
                           path_in_repo = NULL,
                           repo_type = "model",
                           commit_message = NULL,
                           token = NULL,
                           overwrite = FALSE,
                           confirm = FALSE, revision = "main") {
  hf_confirm_write(confirm, "upload a file to the Hub")
  repo_type <- hf_match_repo_type(repo_type)
  token <- hf_get_token(token, required = TRUE)
  if (!file.exists(path) || dir.exists(path)) {
    stop("File not found: ", path, call. = FALSE)
  }
  path_in_repo <- path_in_repo %||% basename(path)

  if (!rlang::is_string(path_in_repo) || !nzchar(path_in_repo) ||
      startsWith(path_in_repo, "/") || endsWith(path_in_repo, "/") ||
      grepl("\\\\", path_in_repo) ||
      any(strsplit(path_in_repo, "/", fixed = TRUE)[[1L]] %in% c("", ".", ".."))) {
    stop("Supply a relative file path in `path_in_repo`.", call. = FALSE)
  }
  revision <- utils::URLencode(revision, reserved = TRUE, repeated = TRUE)
  request <- function(action) {
    url <- paste0(hf_repo_api_url(repo_type, repo_id, action), "/", revision)
    httr2::request(url) |> httr2::req_auth_bearer_token(token)
  }
  if (!isTRUE(overwrite)) {
    existing <- request("paths-info") |>
      httr2::req_body_json(list(paths = list(path_in_repo))) |>
      httr2::req_perform() |>
      httr2::resp_body_json()
    if (length(existing)) {
      stop("File already exists in repo: ", path_in_repo, call. = FALSE)
    }
  }

  # Ask the Hub how this repository stores this particular file, sending
  # only a small sample until the upload mode is known.
  size <- file.size(path)
  sample <- list(path = path_in_repo, size = size,
                 sample = openssl::base64_encode(readBin(path, "raw", n = 512L)))
  info <- request("preupload") |>
    httr2::req_body_json(list(files = list(sample))) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
  file <- info$files[[1L]]
  if (!identical(file$path, path_in_repo) || isTRUE(file$shouldIgnore)) {
    stop("Hub rejected or ignored the requested upload path.", call. = FALSE)
  }
  if (identical(file$uploadMode, "regular") || size == 0) {
    contents <- openssl::base64_encode(readBin(path, "raw", n = size))
    item <- list(key = "file", value = list(
      path = path_in_repo, encoding = "base64", content = contents
    ))
  } else if (identical(file$uploadMode, "lfs")) {
    object <- hf_upload_lfs(path, repo_type, repo_id, revision, token, size)
    item <- list(key = "lfsFile", value = c(list(path = path_in_repo, algo = "sha256"), object))
  } else {
    stop("Unsupported Hub storage mode. Use the Hugging Face CLI for Xet uploads.",
         call. = FALSE)
  }

  header <- list(key = "header", value = list(
    summary = commit_message %||% paste("Upload", path_in_repo), description = ""
  ))
  lines <- vapply(list(header, item), function(line) {
    as.character(jsonlite::toJSON(line, auto_unbox = TRUE, digits = NA))
  }, character(1))
  body <- charToRaw(enc2utf8(paste0(lines, "\n", collapse = "")))
  request("commit") |>
    httr2::req_body_raw(body, type = "application/x-ndjson") |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


# Ask for Git LFS basic transfer. Hash and stream the file from disk.
hf_upload_lfs <- function(path, repo_type, repo_id, revision, token, size) {
  con <- file(path, "rb")
  on.exit(close(con), add = TRUE)
  object <- list(oid = unclass(as.character(openssl::sha256(con))), size = size)
  url <- paste0("https://huggingface.co/", hf_repo_url_prefix(repo_type),
                repo_id, ".git/info/lfs/objects/batch")
  mime <- "application/vnd.git-lfs+json"
  batch <- httr2::request(url) |>
    httr2::req_auth_bearer_token(token) |>
    httr2::req_headers(Accept = mime) |>
    httr2::req_body_json(list(operation = "upload", transfers = list("basic"),
                               objects = list(object), hash_algo = "sha256",
                               ref = list(name = utils::URLdecode(revision))), type = mime) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
  result <- batch$objects[[1L]]
  if (!identical(result$oid, object$oid) || !is.null(result$error)) {
    stop("Hub rejected the Git LFS upload.", call. = FALSE)
  }
  if (is.null(result$actions)) return(object) # Already present.
  upload <- result$actions$upload
  if (!rlang::is_string(upload$href) || !startsWith(upload$href, "https://") ||
      !is.null(upload$header$chunk_size)) {
    stop("Expected a signed Git LFS basic upload URL. Use the Hugging Face CLI for multipart uploads.",
         call. = FALSE)
  }
  # Signed storage URLs do not receive the user's Hub credentials.
  httr2::request(upload$href) |>
    httr2::req_method("PUT") |>
    httr2::req_body_file(path, type = "application/octet-stream") |>
    httr2::req_perform()
  verify <- result$actions$verify$href
  if (!is.null(verify)) {
    if (!startsWith(verify, "https://huggingface.co/")) {
      stop("Unexpected Git LFS verification host.", call. = FALSE)
    }
    httr2::request(verify) |>
      httr2::req_auth_bearer_token(token) |>
      httr2::req_body_json(object) |>
      httr2::req_perform()
  }
  object
}


#' Push a Data Frame as a Dataset File
#'
#' Write a data frame to CSV or Parquet and upload it to a Hub dataset
#' repository.
#'
#' @param data A data frame.
#' @param repo_id Character string. Dataset repository ID.
#' @param path_in_repo Character string or NULL. Destination path. Defaults to
#'   "data.csv" or "data.parquet".
#' @param format Character string. One of "csv" or "parquet".
#' @param create_repo Logical. If TRUE, create the dataset repo first with
#'   `exist_ok = TRUE`.
#' @param private Logical. Used when `create_repo = TRUE`.
#' @param commit_message Character string or NULL.
#' @param token Character string or NULL. API token with write scope.
#' @param overwrite Logical. If FALSE, error when the destination already exists.
#' @param confirm Logical. Must be TRUE to perform write operations.
#'
#' @returns The result from `hf_upload_file()`.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_push_dataset(mtcars, "me/mtcars-small", create_repo = TRUE, confirm = TRUE)
#' }
hf_push_dataset <- function(data,
                            repo_id,
                            path_in_repo = NULL,
                            format = c("csv", "parquet"),
                            create_repo = FALSE,
                            private = FALSE,
                            commit_message = NULL,
                            token = NULL,
                            overwrite = FALSE,
                            confirm = FALSE) {
  hf_confirm_write(confirm, "push a dataset to the Hub")
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame.", call. = FALSE)
  }
  format <- match.arg(format)
  token <- hf_get_token(token, required = TRUE)

  if (isTRUE(create_repo)) {
    hf_create_repo(
      repo_id,
      repo_type = "dataset",
      private = private,
      exist_ok = TRUE,
      token = token,
      confirm = confirm
    )
  }

  path_in_repo <- path_in_repo %||% paste0("data.", if (format == "csv") "csv" else "parquet")
  local_path <- tempfile(fileext = paste0(".", format))
  on.exit(unlink(local_path), add = TRUE)

  if (format == "csv") {
    utils::write.csv(data, local_path, row.names = FALSE)
  } else {
    if (!requireNamespace("arrow", quietly = TRUE)) {
      stop("The arrow package is required to write Parquet datasets.", call. = FALSE)
    }
    arrow::write_parquet(data, local_path)
  }

  hf_upload_file(
    local_path,
    repo_id = repo_id,
    path_in_repo = path_in_repo,
    repo_type = "dataset",
    commit_message = commit_message %||% paste0("Upload ", path_in_repo),
    token = token,
    overwrite = overwrite,
    confirm = confirm
  )
}


#' Delete a Hub Repository
#'
#' Delete a model, dataset, or Space repository. This destructive operation is
#' guarded: it requires `confirm = TRUE` and is refused when `CI=true`.
#'
#' @param repo_id Character string. Repository ID.
#' @param repo_type Character string. One of "model", "dataset", or "space".
#' @param token Character string or NULL. API token with write scope.
#' @param confirm Logical. Must be TRUE to delete the repository.
#'
#' @returns The Hub response as text or parsed JSON, or invisible \code{TRUE}
#'   for an empty success response.
#' @export
#'
#' @examples
#' \dontrun{
#' hf_delete_repo("me/old-test-dataset", repo_type = "dataset", confirm = TRUE)
#' }
hf_delete_repo <- function(repo_id,
                           repo_type = "model",
                           token = NULL,
                           confirm = FALSE) {
  hf_confirm_write(confirm, "delete a Hub repository")
  if (tolower(Sys.getenv("CI")) %in% c("true", "1", "yes")) {
    stop("Refusing to delete a Hub repository while CI is set.", call. = FALSE)
  }
  repo_type <- hf_match_repo_type(repo_type)
  token <- hf_get_token(token, required = TRUE)
  parts <- hf_split_repo_id(repo_id)

  body <- purrr::compact(list(
    name = parts$name,
    organization = parts$namespace,
    type = repo_type
  ))

  resp <- httr2::request("https://huggingface.co/api/repos/delete") |>
    httr2::req_auth_bearer_token(token) |>
    httr2::req_body_json(body) |>
    httr2::req_method("DELETE") |>
    httr2::req_error(body = function(resp) {
      body <- tryCatch(httr2::resp_body_json(resp), error = function(e) list())
      paste0("Failed to delete repo '", repo_id, "': ", body$error %||% "Unknown error")
    }) |>
    httr2::req_perform()

  if (!httr2::resp_has_body(resp)) return(invisible(TRUE))
  if (identical(httr2::resp_content_type(resp), "text/plain")) {
    return(httr2::resp_body_string(resp))
  }
  httr2::resp_body_json(resp)
}


hf_tag <- function(prefix, values) {
  if (!length(values)) return(NULL)
  prefix <- paste0(prefix, ":")
  ifelse(startsWith(values, prefix), values, paste0(prefix, values))
}

hf_hub_sort <- function(sort) {
  if (is.null(sort)) return(NULL)
  switch(sort, created = , created_at = "createdAt", updated = ,
         last_modified = "lastModified", trending_score = "trendingScore", sort)
}

hf_hub_gated <- function(gated) {
  if (is.null(gated)) return(NULL)
  if (!rlang::is_bool(gated)) stop("`gated` must be TRUE or FALSE.", call. = FALSE)
  if (gated) "true" else "false"
}

# httr2 normalizes %2F to a path separator when modifying the query.
# Reattach the query to the original path to preserve slashes inside git refs.
hf_hub_query <- function(req, params) {
  updated <- httr2::req_url_query(req, !!!params, .multi = "explode")
  if (!grepl("%", req$url, fixed = TRUE)) return(updated)
  query <- sub("^[^?]*", "", updated$url)
  httr2::req_url(updated, paste0(sub("[?].*$", "", req$url), query))
}

hf_hub_get_json <- function(url, params = NULL, token = NULL,
                            error = "Hub API request failed") {
  req <- httr2::request(url)
  if (!is.null(token)) {
    req <- httr2::req_auth_bearer_token(req, token)
  }
  params <- purrr::compact(params %||% list())
  if (length(params) > 0) {
    req <- hf_hub_query(req, params)
  }
  req |>
    hf_req_retry() |>
    httr2::req_error(body = function(resp) error) |>
    httr2::req_perform() |>
    httr2::resp_body_json()
}


hf_hub_paginated_get <- function(url, params = NULL, limit = 30, token = NULL,
                                 error = "Hub API request failed", page_size = 100L,
                                 map_page = identity) {
  if (!is.numeric(limit) || length(limit) != 1L || is.na(limit) ||
      limit < 0 || limit != trunc(limit)) {
    stop("`limit` must be a non-negative whole number or Inf.", call. = FALSE)
  }
  if (limit == 0) {
    return(list())
  }

  # Pages are collected and combined once at the end, because appending each page
  # to one growing list would copy every earlier record on every request.
  pages <- list()
  n_records <- 0
  next_url <- NULL
  remaining <- limit

  repeat {
    page_limit <- min(page_size, remaining)
    req <- httr2::request(next_url %||% url)
    if (!is.null(token)) {
      req <- httr2::req_auth_bearer_token(req, token)
    }
    if (is.null(next_url)) {
      page_params <- c(purrr::compact(params %||% list()), list(limit = page_limit))
      req <- hf_hub_query(req, page_params)
    }
    resp <- req |>
      hf_req_retry() |>
      httr2::req_error(body = function(resp) error) |>
      httr2::req_perform()
    page <- httr2::resp_body_json(resp)
    if (length(page) == 0) {
      break
    }
    pages[[length(pages) + 1L]] <- map_page(page)
    n_records <- n_records + length(page)

    if (!is.infinite(remaining)) {
      remaining <- limit - n_records
      if (remaining <= 0) break
    }

    next_url <- hf_link_next(httr2::resp_header(resp, "link"))
    if (is.null(next_url)) {
      break
    }
    if (!startsWith(next_url, "https://huggingface.co/api/") ||
        identical(next_url, req$url)) {
      stop("Invalid Hub pagination link.", call. = FALSE)
    }
  }

  out <- if (length(pages) > 0) do.call(c, pages) else list()
  if (!is.infinite(limit)) {
    out <- utils::head(out, limit)
  }
  out
}


# Binds Hub API records into a tibble with one row per record.
#
# `row` maps one record to a named list of cells: length-one values, with
# list-column cells wrapped in `list()`. Each column is combined in one
# vectorized step instead of building a tibble for every record. If any cell is
# not length one, or a column mixes list and atomic cells, the records are bound
# row by row instead, so the result always matches binding one-row tibbles.
hf_bind_records <- function(records, row) {
  cells <- lapply(records, row)
  fields <- names(cells[[1]])

  columns <- lapply(fields, function(field) {
    values <- lapply(cells, .subset2, field)
    if (any(lengths(values) != 1L)) {
      return(NULL)
    }
    column <- unlist(values, recursive = FALSE, use.names = FALSE)
    if (is.list(column) && !all(vapply(values, is.list, logical(1)))) {
      return(NULL)
    }
    column
  })

  if (any(vapply(columns, is.null, logical(1)))) {
    return(dplyr::bind_rows(lapply(cells, function(cell) {
      do.call(tibble::tibble, cell)
    })))
  }

  names(columns) <- fields
  tibble::as_tibble(columns)
}


hf_link_next <- function(link) {
  if (is.null(link) || !nzchar(link)) {
    return(NULL)
  }
  links <- strsplit(link, ",(?=\\s*<)", perl = TRUE)[[1]]
  next_link <- links[grepl('rel="next"', links, fixed = TRUE)]
  if (length(next_link) == 0) {
    return(NULL)
  }
  sub("^\\s*<([^>]+)>.*$", "\\1", next_link[[1]])
}


hf_match_repo_type <- function(repo_type) {
  match.arg(repo_type, c("model", "dataset", "space"))
}


hf_repo_api_plural <- function(repo_type) {
  switch(repo_type,
    model = "models",
    dataset = "datasets",
    space = "spaces"
  )
}


hf_repo_url_prefix <- function(repo_type) {
  switch(repo_type,
    model = "",
    dataset = "datasets/",
    space = "spaces/"
  )
}


hf_repo_api_url <- function(repo_type, repo_id, ...) {
  parts <- vapply(list(...), utils::URLencode, character(1), reserved = FALSE)
  paste(
    c("https://huggingface.co/api", hf_repo_api_plural(repo_type), repo_id, parts),
    collapse = "/"
  )
}


hf_file_path <- function(path) {
  parts <- strsplit(path, "/", fixed = TRUE)[[1L]]
  paste(vapply(parts, utils::URLencode, character(1), reserved = TRUE, repeated = TRUE),
        collapse = "/")
}

hf_repo_resolve_url <- function(repo_type, repo_id, revision, filename) {
  paste0(
    "https://huggingface.co/",
    hf_repo_url_prefix(repo_type),
    repo_id,
    "/resolve/",
    utils::URLencode(revision, reserved = TRUE),
    "/",
    hf_file_path(filename)
  )
}


hf_download_dest <- function(filename, dest = NULL) {
  if (is.null(dest)) {
    ext <- tools::file_ext(filename)
    return(tempfile(fileext = if (nzchar(ext)) paste0(".", ext) else ""))
  }
  if (dir.exists(dest)) {
    return(file.path(dest, basename(filename)))
  }
  dest
}


hf_split_repo_id <- function(repo_id) {
  if (!is.character(repo_id) || length(repo_id) != 1L || is.na(repo_id) ||
      !nzchar(repo_id)) {
    stop("`repo_id` must be a non-empty character scalar.", call. = FALSE)
  }
  parts <- strsplit(repo_id, "/", fixed = TRUE)[[1]]
  if (length(parts) == 1L) {
    return(list(namespace = NULL, name = parts[[1]]))
  }
  if (length(parts) == 2L && all(nzchar(parts))) {
    return(list(namespace = parts[[1]], name = parts[[2]]))
  }
  stop("`repo_id` must be a repository name or 'namespace/name'.", call. = FALSE)
}


hf_confirm_write <- function(confirm, action) {
  if (!identical(confirm, TRUE)) {
    stop(
      "Refusing to ", action, " without `confirm = TRUE`.",
      call. = FALSE
    )
  }
  invisible(TRUE)
}


hf_empty_providers <- function() {
  tibble::tibble(
    model_id = character(),
    provider = character(),
    status = character(),
    task = character(),
    context_length = integer(),
    input_price = numeric(),
    output_price = numeric(),
    is_free = logical(),
    supports_tools = logical(),
    supports_structured_output = logical(),
    first_token_latency_ms = numeric(),
    throughput = numeric(),
    is_model_author = logical(),
    provider_name = character(),
    max_completion_tokens = integer(),
    cache_read_price = numeric(),
    cache_write_price = numeric(),
    quantization = character(),
    uptime_last_day_percent = numeric(),
    supported_parameters = list(),
    input_modalities = list(),
    output_modalities = list(),
    reasoning = list()
  )
}
