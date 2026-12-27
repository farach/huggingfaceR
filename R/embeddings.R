#' Generate Text Embeddings
#'
#' Generate dense vector representations (embeddings) for text using transformer models.
#' Useful for semantic similarity, clustering, and as features for ML models.
#' Vector inputs are sent in a single batched Inference API request when possible,
#' which is substantially faster than one API request per text.
#'
#' @param text Character vector of text(s) to embed.
#' @param model Character string. Model ID from Hugging Face Hub.
#'   Default: "BAAI/bge-small-en-v1.5" (384-dim embeddings).
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#'   When provided, requests are sent to this URL instead of the public
#'   Inference API. Use for models deployed on dedicated Inference Endpoints.
#' @inheritParams hf_embed_batch
#' @param ... Reserved for future use.
#'
#' @returns A tibble with columns: text, embedding (list-column of numeric vectors), n_dims
#' @export
#'
#' @examples
#' \dontrun{
#' # Generate embeddings
#' embeddings <- hf_embed(c("Hello world", "Goodbye world"))
#'
#' # Access embedding vectors
#' embeddings$embedding[[1]]  # First embedding vector
#' }
hf_embed <- function(text,
                     model = hf_default_model("embed"),
                     token = NULL,
                     endpoint_url = NULL,
                     ..., api = "auto", dimensions = NULL,
                     encoding_format = NULL) {
  
  if (length(text) == 0) {
    return(tibble::tibble(text = character(), embedding = list(), n_dims = integer()))
  }
  
  result <- tibble::tibble(
    text = text,
    embedding = rep(list(NULL), length(text)),
    n_dims = rep(NA_integer_, length(text))
  )

  valid_idx <- which(!is.na(text))
  if (length(valid_idx) == 0) {
    return(result)
  }

  batch_result <- hf_embed_batch(
    text = text[valid_idx],
    model = model,
    token = token,
    batch_size = length(valid_idx),
    max_active = 1L,
    progress = FALSE,
    endpoint_url = endpoint_url,
    api = api, dimensions = dimensions, encoding_format = encoding_format
  )

  if (any(batch_result$.error)) {
    stop(batch_result$.error_msg[which(batch_result$.error)[1]], call. = FALSE)
  }

  result$embedding[valid_idx] <- batch_result$embedding
  result$n_dims[valid_idx] <- batch_result$n_dims
  result
}


#' Compute Pairwise Similarity
#'
#' Compute cosine similarity between all pairs of embeddings. Embeddings are
#' grouped by dimension and each group is scored with one matrix
#' cross-product, so the work is done by compiled linear algebra rather than
#' by R code for each pair. Invalid, zero-length, zero-norm, non-finite, or
#' dimension-mismatched pairs return \code{NA_real_}.
#' A value of 1 means two vectors point in the same direction. Compare
#' vectors from the same model and settings. The score alone cannot
#' establish that two texts have the same meaning.
#'
#' @param embeddings A tibble with an 'embedding' column (from hf_embed).
#' @param text_col Character string. Name of the text column. Default: "text".
#'
#' @returns A tibble with columns: text_1, text_2, similarity.
#' @export
#'
#' @examples
#' # Constructed vectors illustrate direction without making an API call.
#' vectors <- tibble::tibble(
#'   text = c("east", "twice as far east", "north"),
#'   embedding = list(c(1, 0), c(2, 0), c(0, 1))
#' )
#' hf_similarity(vectors)
#'
#' \dontrun{
#' sentences <- c("I love cats", "I adore felines", "Dogs are great")
#' embeddings <- hf_embed(sentences)
#' similarities <- hf_similarity(embeddings)
#' }
hf_similarity <- function(embeddings, text_col = "text") {
  
  if (!text_col %in% names(embeddings)) {
    stop(paste0("Column '", text_col, "' not found in embeddings"), call. = FALSE)
  }
  
  if (!"embedding" %in% names(embeddings)) {
    stop("Column 'embedding' not found. Use hf_embed() to generate embeddings first.",
         call. = FALSE)
  }
  
  n <- nrow(embeddings)
  if (n < 2) {
    return(tibble::tibble(text_1 = character(), text_2 = character(), similarity = numeric()))
  }

  # Every i < j pair, in the order utils::combn(n, 2) produces, built with
  # vectorized primitives instead of an interpreted loop over the pairs.
  first <- rep.int(seq_len(n - 1L), (n - 1L):1L)
  second <- sequence((n - 1L):1L, from = 2L:n)

  tibble::tibble(
    text_1 = embeddings[[text_col]][first],
    text_2 = embeddings[[text_col]][second],
    similarity = hf_pairwise_cosine(embeddings$embedding)
  )
}


# Cosine similarity for every i < j pair of `embeddings`, in utils::combn()
# order.
#
# Embeddings are grouped by dimension. Each group is normalized once and scored
# with a single BLAS cross-product. Every column of that symmetric matrix then
# fills one contiguous block of pairs, so no R code runs per pair. Pairs that
# cannot be compared (missing, non-numeric, zero-length, zero-norm,
# non-finite, or of different dimensions) are NA.
hf_pairwise_cosine <- function(embeddings) {
  n <- length(embeddings)
  similarity <- rep(NA_real_, n * (n - 1) / 2)
  sizes <- lengths(embeddings)
  comparable <- sizes > 0L & vapply(embeddings, is.numeric, logical(1))

  for (size in unique(sizes[comparable])) {
    members <- which(comparable & sizes == size)
    unit <- hf_unit_columns(embeddings[members], size)
    members <- members[unit$usable]
    k <- length(members)
    if (k < 2L) {
      next
    }

    scores <- crossprod(unit$matrix)
    for (a in seq_len(k - 1L)) {
      i <- members[a]
      # Pair (i, j) sits at position (i - 1) * n - (i - 1) * i / 2 + (j - i).
      offset <- (i - 1) * n - (i - 1) * i / 2 - i
      if (k == n) {
        # Every embedding is usable, so pairs (i, i + 1..n) are contiguous both
        # in the result and in column i of the score matrix.
        similarity[(offset + a + 1):(offset + n)] <- scores[((a - 1) * k + a + 1):(a * k)]
      } else {
        later <- (a + 1L):k
        similarity[offset + members[later]] <- scores[later, a]
      }
    }
  }

  similarity
}


# Cosine similarity between each embedding and one query vector.
#
# Embeddings with the query's dimension are stacked in cache-sized blocks (by
# default about 2^18 values) and scored with a BLAS matrix-vector product, which
# keeps temporary memory small for large corpora. Missing, non-numeric,
# zero-norm, non-finite, or dimension-mismatched embeddings score NA.
hf_cosine_to_query <- function(embeddings, query, block_size = NULL) {
  similarity <- rep(NA_real_, length(embeddings))
  size <- length(query)
  if (!is.numeric(query) || size == 0L) {
    return(similarity)
  }

  query <- as.double(query)
  query_norm <- sqrt(sum(query * query))
  candidates <- which(
    lengths(embeddings) == size & vapply(embeddings, is.numeric, logical(1))
  )
  if (!is.finite(query_norm) || query_norm == 0 || length(candidates) == 0L) {
    return(similarity)
  }

  block_size <- block_size %||% max(1L, as.integer(2^18 %/% size))
  for (start in seq.int(1L, length(candidates), by = block_size)) {
    rows <- candidates[start:min(start + block_size - 1L, length(candidates))]
    mat <- hf_stack_columns(embeddings[rows], size)
    norms <- sqrt(colSums(mat * mat))
    scores <- drop(crossprod(mat, query)) / (norms * query_norm)
    scores[!(is.finite(norms) & norms > 0)] <- NA_real_
    similarity[rows] <- scores
  }

  similarity
}


# Stacks equal-length numeric vectors as the columns of a double matrix.
# unlist() already returns a fresh vector, so setting its dimensions in place
# avoids the second full copy that matrix() would make.
hf_stack_columns <- function(vectors, size) {
  mat <- as.double(unlist(vectors, use.names = FALSE))
  dim(mat) <- c(size, length(mat) %/% size)
  mat
}


# Stacks equal-length numeric vectors as the columns of a matrix scaled to unit
# length. Vectors with a zero or non-finite norm cannot be normalized, so they
# are dropped and flagged as FALSE in `usable`.
hf_unit_columns <- function(vectors, size) {
  mat <- hf_stack_columns(vectors, size)
  norms <- sqrt(colSums(mat * mat))
  usable <- is.finite(norms) & norms > 0
  if (!all(usable)) {
    mat <- mat[, usable, drop = FALSE]
    norms <- norms[usable]
  }
  list(matrix = mat / rep(norms, each = size), usable = usable)
}

# Stacks embedding vectors as the rows of a matrix, one row per vector.
# rbind() is internal C code and benchmarks faster than unlist() plus t(), but
# it silently recycles short vectors, so ragged input is rejected first.
hf_rbind_embeddings <- function(vectors) {
  if (length(vectors) == 0L) {
    return(matrix(numeric(), 0L, 0L))
  }
  sizes <- lengths(vectors)
  if (any(sizes != sizes[1L])) {
    stop("Embeddings have different lengths, so they cannot be combined. ",
         "Make sure every embedding comes from the same model.", call. = FALSE)
  }
  do.call(rbind, unname(vectors))
}


#' Dimensionality Reduction with UMAP
#'
#' Reduce embedding dimensions to 2D using UMAP for visualization.
#' Requires the 'uwot' package to be installed.
#'
#' @param text Character vector of text(s) to embed and reduce.
#' @param model Character string. Model ID for generating embeddings.
#'   Default: "BAAI/bge-small-en-v1.5".
#' @param token Character string or NULL. API token for authentication.
#' @param endpoint_url Character string or NULL. A custom Inference Endpoint URL.
#' @param n_neighbors Integer. UMAP n_neighbors parameter. Default: 15.
#' @param min_dist Numeric. UMAP min_dist parameter. Default: 0.1.
#' @param ... Additional arguments passed to uwot::umap().
#'
#' @returns A tibble with columns: text, umap_1, umap_2. It has one row per
#'   input, and rows whose text is `NA` get `NA` coordinates.
#' @export
#'
#' @examples
#' \dontrun{
#' # Hosted embeddings require a token. Install uwot first.
#' texts <- c("cat", "dog", "kitten", "puppy", "car", "truck")
#' set.seed(42)
#' coords <- hf_embed_umap(texts, n_neighbors = 3)
#' coords[c("text", "umap_1", "umap_2")]
#' }
hf_embed_umap <- function(text,
                          model = hf_default_model("embed"),
                          token = NULL,
                          endpoint_url = NULL,
                          n_neighbors = 15,
                          min_dist = 0.1,
                          ...) {
  
  if (!requireNamespace("uwot", quietly = TRUE)) {
    stop("Package 'uwot' is required for UMAP. Install it with: install.packages('uwot')",
         call. = FALSE)
  }
  
  # Generate embeddings
  embeddings <- hf_embed(text, model = model, token = token, endpoint_url = endpoint_url)
  
  valid_idx <- which(lengths(embeddings$embedding) > 0L)
  
  if (length(valid_idx) == 0) {
    stop("No valid embeddings generated. All inputs may be NA or invalid.",
         call. = FALSE)
  }
  
  emb_matrix <- hf_rbind_embeddings(embeddings$embedding[valid_idx])
  
  umap_coords <- uwot::umap(
    emb_matrix,
    n_neighbors = n_neighbors,
    min_dist = min_dist,
    ...
  )
  
  # Inputs without an embedding keep their row with NA coordinates.
  umap_1 <- umap_2 <- rep(NA_real_, length(text))
  umap_1[valid_idx] <- umap_coords[, 1]
  umap_2[valid_idx] <- umap_coords[, 2]
  tibble::tibble(text = text, umap_1 = umap_1, umap_2 = umap_2)
}
