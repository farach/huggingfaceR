# List Models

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

  A search term or regular expression. Defaults to NULL (return all
  results).

## Value

A tibble with a \`model\` column containing matching model IDs.

## See also

<https://huggingface.co/docs/hub/searching-the-hub>

## Examples

``` r
if (FALSE) { # \dontrun{
hf_list_models("bert-base-cased")
} # }
```
