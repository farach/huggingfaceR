# List Public Model IDs

List public model IDs on the Hub. A plain search term can narrow the
request. Omitting the pattern or using a complex regular expression can
require scanning the entire catalog. For a limited number of results,
use
[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md).

## Usage

``` r
hf_list_models(pattern = NULL)
```

## Arguments

- pattern:

  A case-insensitive regular expression, or `NULL` for all results. Use
  `^` and `$` to match a complete value.

## Value

A tibble with a `model` column containing matching model IDs.

## Details

This function queries public Hub metadata directly from R without
Python.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_models("^distilbert/distilbert-base-uncased$")
} # }
```
