# Compute Pairwise Similarity

Compute cosine similarity between all pairs of embeddings. Embeddings
are grouped by dimension and each group is scored with one matrix
cross-product, so the work is done by compiled linear algebra rather
than by R code for each pair. Invalid, zero-length, zero-norm,
non-finite, or dimension-mismatched pairs return `NA_real_`. A value of
1 means two vectors point in the same direction. Compare vectors from
the same model and settings. The score alone cannot establish that two
texts have the same meaning.

## Usage

``` r
hf_similarity(embeddings, text_col = "text")
```

## Arguments

- embeddings:

  A tibble with an 'embedding' column (from hf_embed).

- text_col:

  Character string. Name of the text column. Default: "text".

## Value

A tibble with columns: text_1, text_2, similarity.

## Examples

``` r
# Constructed vectors illustrate direction without making an API call.
vectors <- tibble::tibble(
  text = c("east", "twice as far east", "north"),
  embedding = list(c(1, 0), c(2, 0), c(0, 1))
)
hf_similarity(vectors)
#> # A tibble: 3 × 3
#>   text_1            text_2            similarity
#>   <chr>             <chr>                  <dbl>
#> 1 east              twice as far east          1
#> 2 east              north                      0
#> 3 twice as far east north                      0

if (FALSE) { # \dontrun{
sentences <- c("I love cats", "I adore felines", "Dogs are great")
embeddings <- hf_embed(sentences)
similarities <- hf_similarity(embeddings)
} # }
```
