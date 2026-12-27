# Cluster Texts by Semantic Similarity

Perform k-means clustering on text embeddings.

## Usage

``` r
hf_cluster_texts(data, k = 3, ...)
```

## Arguments

- data:

  A data frame with an 'embedding' column (from hf_embed_text).

- k:

  Integer. Number of clusters. Default: 3.

- ...:

  Additional arguments passed to stats::kmeans().

## Value

The input data frame with an added 'cluster' column.

## Examples

``` r
# Constructed vectors keep the example offline.
docs <- tibble::tibble(
  text = c("garden rose", "garden lily", "train ticket", "train station"),
  embedding = list(c(1, 0), c(1, 0.1), c(0, 1), c(0.1, 1))
)
grouped <- hf_cluster_texts(docs, k = 2, nstart = 5)
grouped[c("text", "cluster")]
#> # A tibble: 4 × 2
#>   text          cluster
#>   <chr>           <int>
#> 1 garden rose         1
#> 2 garden lily         1
#> 3 train ticket        2
#> 4 train station       2
```
