# List Dataset Tags Used by Models

List dataset tags used by models on the Hub. For dataset repositories,
use
[`hf_search_datasets()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_datasets.md).

## Usage

``` r
hf_list_datasets(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A character vector of matching tag IDs, including the `dataset:` prefix.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_datasets("imdb")
} # }
```
