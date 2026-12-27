# Check Which Dataset Viewer Features Work for a Dataset

Report whether the Hugging Face dataset viewer can preview, page
through, search, filter, and summarize each dataset. Use it before
calling
[`hf_load_dataset()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_dataset.md),
[`hf_dataset_search()`](https://farach.github.io/huggingfaceR/dev/reference/hf_dataset_search.md),
[`hf_dataset_filter()`](https://farach.github.io/huggingfaceR/dev/reference/hf_dataset_filter.md),
or
[`hf_dataset_statistics()`](https://farach.github.io/huggingfaceR/dev/reference/hf_dataset_statistics.md).

## Usage

``` r
hf_dataset_validity(dataset, token = NULL)
```

## Arguments

- dataset:

  Character vector of dataset IDs. Short names are resolved as in
  [`hf_load_dataset()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_dataset.md).

- token:

  Character string or NULL. API token for private or gated datasets.

## Value

A tibble with one row per dataset and logical columns `viewer` (rows can
be loaded), `preview`, `search`, `filter`, and `statistics`.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_dataset_validity(c("stanfordnlp/imdb", "openai/gdpval"))
} # }
```
