# List Datasets

List dataset tags used by models on the Hub. For dataset repositories,
use
[`hf_search_datasets()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_datasets.md).

## Usage

``` r
hf_list_datasets(pattern = NULL)
```

## Arguments

- pattern:

  A search term or regular expression. Defaults to NULL (return all
  results).

## Value

A character vector of matching tag IDs, including the `dataset:` prefix.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_datasets("imdb")
} # }
```
