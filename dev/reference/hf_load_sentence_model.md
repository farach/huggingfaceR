# Load a Sentence Transformers model to extract sentence/document embeddings

Load a Sentence Transformers model to extract sentence/document
embeddings

## Usage

``` r
hf_load_sentence_model(model_id, ...)
```

## Arguments

- model_id:

  The id of a sentence-transformers model. Use hf_search_models(author =
  'sentence-transformers') to find suitable models.

- ...:

  Sent to model call, could include arguments such as use_auth_token =
  auth_token, device = device etc.

## Value

A Huggingface model ready for prediction.

## See also

<https://huggingface.co/sentence-transformers>

## Examples

``` r
if (FALSE) { # \dontrun{
# Requires the optional local Python environment and model files.
sentences <- c("A dog runs.", "A puppy runs.", "Water freezes.")
model <- hf_load_sentence_model("sentence-transformers/paraphrase-MiniLM-L6-v2")
vectors <- as.matrix(model$encode(sentences))
rownames(vectors) <- sentences
round(as.matrix(stats::dist(vectors)), 2)
} # }
```
