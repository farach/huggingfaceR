# Find Nearest Neighbors by Semantic Similarity

Find the k most similar texts to a query text based on embedding
similarity. Similarities are computed with a blocked matrix-vector
product. Embeddings that are missing, non-numeric, zero-norm,
non-finite, or of a different dimension than the query embedding have an
`NA` similarity and sort last.

## Usage

``` r
hf_nearest_neighbors(
  data,
  query,
  k = 5,
  text_col = "text",
  model = hf_default_model("embed"),
  token = NULL
)
```

## Arguments

- data:

  A data frame with an 'embedding' column (from hf_embed_text).

- query:

  Character string. The query text to compare against.

- k:

  Integer. Number of nearest neighbors to return. Default: 5.

- text_col:

  Character string. Name of text column. Default: "text".

- model:

  Character string. Model to use for query embedding. Should match the
  model used for data embeddings.

- token:

  Character string or NULL. API token for authentication.

## Value

Up to k input rows with a `similarity` column, sorted from highest to
lowest similarity. Missing scores sort last.

## Examples

``` r
if (FALSE) { # \dontrun{
docs <- tibble::tibble(text = c("train a model", "order lunch"))
docs |>
  hf_embed_text(text) |>
  hf_nearest_neighbors("machine learning", k = 1)
} # }
```
