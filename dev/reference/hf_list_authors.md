# List Model Authors on the Hub

List authors of public models on the Hub. A plain search term can narrow
the request. Omitting the pattern or using a complex regular expression
can require scanning the entire model catalog.

## Usage

``` r
hf_list_authors(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A character vector of matching model authors.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_authors(pattern = "^distilbert$")
} # }
```
