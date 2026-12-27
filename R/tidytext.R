#' Embed Text with Tidytext Compatibility
#'
#' Generate embeddings for text in a tidy data frame.
#' Designed to work seamlessly with tidytext workflows.
#'
#' @param data A data frame or tibble.
#' @param text_col Unquoted column name containing text to embed.
#' @param model Character string. Hugging Face model ID for embeddings.
#'   Default: "BAAI/bge-small-en-v1.5".
#' @param token Character string or NULL. API token for authentication.
#' @param keep_text Logical. Keep original text column? Default: TRUE.
#'
#' @returns The input data frame with added embedding and n_dims columns.
#' @export
#'
#' @examples
#' \dontrun{
#' library(dplyr)
#' library(tidytext)
#'
#' # Embed documents
#' docs <- tibble(
#'   doc_id = 1:3,
#'   text = c("I love R", "Python is great", "Julia is fast")
#' )
#'
#' docs_embedded <- docs |>
#'   hf_embed_text(text)
#'
#' # Find similar documents
#' docs_embedded |>
#'   hf_nearest_neighbors("I love R", k = 2)
#' }
hf_embed_text <- function(data, text_col,
                          model = hf_default_model("embed"),
                          token = NULL,
                          keep_text = TRUE) {
  
  text_col_name <- rlang::as_name(rlang::enquo(text_col))
  
  if (!text_col_name %in% names(data)) {
    stop(paste0("Column '", text_col_name, "' not found in data"), call. = FALSE)
  }
  
  # Generate embeddings
  embeddings <- hf_embed(
    text = data[[text_col_name]],
    model = model,
    token = token
  )
  
  # Add to data
  result <- data
  result$embedding <- embeddings$embedding
  result$n_dims <- embeddings$n_dims
  
  if (!keep_text) {
    result[[text_col_name]] <- NULL
  }
  
  result
}


#' Find Nearest Neighbors by Semantic Similarity
#'
#' Find the k most similar texts to a query text based on embedding similarity.
#' Similarities are computed with a blocked matrix-vector product. Embeddings
#' that are missing, non-numeric, zero-norm, non-finite, or of a different
#' dimension than the query embedding have an \code{NA} similarity and sort last.
#'
#' @param data A data frame with an 'embedding' column (from hf_embed_text).
#' @param query Character string. The query text to compare against.
#' @param k Integer. Number of nearest neighbors to return. Default: 5.
#' @param text_col Character string. Name of text column. Default: "text".
#' @param model Character string. Model to use for query embedding.
#'   Should match the model used for data embeddings.
#' @param token Character string or NULL. API token for authentication.
#'
#' @returns Up to k input rows with a \code{similarity} column, sorted from
#'   highest to lowest similarity. Missing scores sort last.
#' @export
#'
#' @examples
#' \dontrun{
#' docs <- tibble::tibble(text = c("train a model", "order lunch"))
#' docs |>
#'   hf_embed_text(text) |>
#'   hf_nearest_neighbors("machine learning", k = 1)
#' }
hf_nearest_neighbors <- function(data,
                                 query,
                                 k = 5,
                                 text_col = "text",
                                 model = hf_default_model("embed"),
                                 token = NULL) {
  
  if (!"embedding" %in% names(data)) {
    stop("Data must have an 'embedding' column. Use hf_embed_text() first.",
         call. = FALSE)
  }
  
  # Embed query
  query_emb <- hf_embed(query, model = model, token = token)$embedding[[1]]
  
  # Add similarity column and sort
  result <- data
  result$similarity <- hf_cosine_to_query(data$embedding, query_emb)
  
  result |>
    dplyr::arrange(dplyr::desc(similarity)) |>
    dplyr::slice_head(n = k)
}


#' Cluster Texts by Semantic Similarity
#'
#' Perform k-means clustering on text embeddings.
#'
#' @param data A data frame with an 'embedding' column (from hf_embed_text).
#' @param k Integer. Number of clusters. Default: 3.
#' @param ... Additional arguments passed to stats::kmeans().
#'
#' @returns The input data frame with an added 'cluster' column.
#' @export
#'
#' @examples
#' # Constructed vectors keep the example offline.
#' docs <- tibble::tibble(
#'   text = c("garden rose", "garden lily", "train ticket", "train station"),
#'   embedding = list(c(1, 0), c(1, 0.1), c(0, 1), c(0.1, 1))
#' )
#' grouped <- hf_cluster_texts(docs, k = 2, nstart = 5)
#' grouped[c("text", "cluster")]
hf_cluster_texts <- function(data, k = 3, ...) {
  
  if (!"embedding" %in% names(data)) {
    stop("Data must have an 'embedding' column. Use hf_embed_text() first.",
         call. = FALSE)
  }
  
  # Filter out NULL embeddings
  valid_idx <- !sapply(data$embedding, is.null)
  
  if (sum(valid_idx) == 0) {
    stop("No valid embeddings found. All embeddings are NULL.",
         call. = FALSE)
  }
  
  # Convert embeddings to matrix (only valid ones)
  emb_matrix <- hf_rbind_embeddings(data$embedding[valid_idx])
  
  # Perform k-means clustering
  clusters <- stats::kmeans(emb_matrix, centers = k, ...)
  
  # Add cluster assignments (only to valid rows)
  data$cluster <- NA_integer_
  data$cluster[valid_idx] <- clusters$cluster
  
  data
}


#' Extract Semantic Topics from Text
#'
#' Cluster the embeddings, count words within each cluster and keep
#' the most frequent terms. Common words can appear in several clusters.
#' This function runs k-means again even if the input has a cluster column.
#'
#' @param data A data frame with text and embeddings.
#' @param text_col Character string. Name of text column.
#' @param k Integer. Number of topics/clusters. Default: 5.
#' @param top_n Integer. Number of top words per topic. Default: 10.
#'
#' @returns A tibble with one row per reported cluster. The \code{cluster}
#'   column identifies the group and \code{topic_terms} lists its most
#'   frequent words, separated by commas.
#' @export
#'
#' @examples
#' # These constructed vectors require no model or token.
#' docs <- tibble::tibble(
#'   text = c("garden rose", "garden lily", "train ticket", "train station"),
#'   embedding = list(c(1, 0), c(1, 0.1), c(0, 1), c(0.1, 1))
#' )
#' if (requireNamespace("tidytext", quietly = TRUE)) {
#'   set.seed(42)
#'   hf_extract_topics(docs, k = 2, top_n = 1)
#' }
hf_extract_topics <- function(data,
                              text_col = "text",
                              k = 5,
                              top_n = 10) {
  
  if (!requireNamespace("tidytext", quietly = TRUE)) {
    stop("Package 'tidytext' is required. Install it with: install.packages('tidytext')",
         call. = FALSE)
  }
  
  # Cluster texts
  clustered <- hf_cluster_texts(data, k = k)
  
  # For each cluster, find most common words
  topics <- clustered |>
    dplyr::select(dplyr::all_of(c(text_col, "cluster"))) |>
    tidytext::unnest_tokens(word, dplyr::all_of(text_col)) |>
    dplyr::count(cluster, word, sort = TRUE) |>
    dplyr::group_by(cluster) |>
    dplyr::slice_head(n = top_n) |>
    dplyr::summarise(
      topic_terms = paste(word, collapse = ", "),
      .groups = "drop"
    )
  
  topics
}
