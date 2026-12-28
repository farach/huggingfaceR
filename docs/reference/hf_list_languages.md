# List Languages

Find language IDs by code or label. A language name can match more than
one ID. Inspect the result before choosing a filter.

## Usage

``` r
hf_list_languages(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A character vector of matching language tags.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_languages("^English$")
} # }
```
