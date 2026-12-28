# List Libraries

Find library IDs by name or label. Pass an ID to the `library` argument
of
[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md).

## Usage

``` r
hf_list_libraries(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A character vector of matching library IDs.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_libraries("pytorch|tensorflow")
} # }
```
