# Extract Semantic Topics from Text

Cluster the embeddings, count words within each cluster and keep the
most frequent terms. Common words can appear in several clusters. This
function runs k-means again even if the input has a cluster column.

## Usage

``` r
hf_extract_topics(data, text_col = "text", k = 5, top_n = 10)
```

## Arguments

- data:

  A data frame with text and embeddings.

- text_col:

  Character string. Name of text column.

- k:

  Integer. Number of topics/clusters. Default: 5.

- top_n:

  Integer. Number of top words per topic. Default: 10.

## Value

A tibble with one row per reported cluster. The `cluster` column
identifies the group and `topic_terms` lists its most frequent words,
separated by commas.

## Examples

``` r
# These constructed vectors require no model or token.
docs <- tibble::tibble(
  text = c("garden rose", "garden lily", "train ticket", "train station"),
  embedding = list(c(1, 0), c(1, 0.1), c(0, 1), c(0.1, 1))
)
if (requireNamespace("tidytext", quietly = TRUE)) {
  set.seed(42)
  hf_extract_topics(docs, k = 2, top_n = 1)
}
#> # A tibble: 2 × 2
#>   cluster topic_terms
#>     <int> <chr>
#> 1       1 garden
#> 2       2 train
```
