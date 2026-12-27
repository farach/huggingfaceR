#' Load a Sentence Transformers model to extract sentence/document embeddings
#'
#'
#' @param ... Sent to model call, could include arguments such as use_auth_token = auth_token, device = device etc.
#' @param model_id The id of a sentence-transformers model. Use hf_search_models(author = 'sentence-transformers') to find suitable models.
#' @returns A Huggingface model ready for prediction.
#' @export
#'
#' @examples
#' \dontrun{
#' # Requires the optional local Python environment and model files.
#' sentences <- c("A dog runs.", "A puppy runs.", "Water freezes.")
#' model <- hf_load_sentence_model("sentence-transformers/paraphrase-MiniLM-L6-v2")
#' vectors <- as.matrix(model$encode(sentences))
#' rownames(vectors) <- sentences
#' round(as.matrix(stats::dist(vectors)), 2)
#' }
#' @seealso
#' \url{https://huggingface.co/sentence-transformers}
hf_load_sentence_model <- function(model_id, ...) {
  hf_import_sentence_transformers()

  model <-
    reticulate::py$sentence_transformer(model_name_or_path = model_id, ...)

  model
}

#' Use a Sentence Transformers pipeline to extract document(s)/sentence(s) embedding(s)
#'
#' @param model Model object you loaded with `hf_load_sentence_model()`
#' @param text The text, or texts, you wish to embed/encode.
#' @param batch_size How many texts to embed at once.
#' @param show_progress_bar Whether to print a progress bar in the console or not.
#' @param tidy Whether to tidy the output into a tibble or not.
#' @param ... other args sent to the model's encode method, e.g. device = device
#'
#' @return n-dimensional embeddings for every input `text`
#' @export
#' @examples
#' \dontrun{
#' text <- c("There are things we do know, things we don't know, and then there is quantum mechanics.")
#' sentence_mod <- hf_load_sentence_model("paraphrase-MiniLM-L6-v2")
#' embeddings <- hf_sentence_encode(model = sentence_mod, text, show_progress_bar = TRUE)
#' }
hf_sentence_encode <- function(model, text, batch_size = 64L, show_progress_bar = TRUE, tidy = TRUE, ...){

  embedding <-model$encode(text, batch_size = batch_size, show_progress_bar = TRUE, ...)

  if(tidy){
    embedding <- embedding %>%
      as.data.frame() %>%
      tibble::as_tibble()
  }
  return(embedding)
}
