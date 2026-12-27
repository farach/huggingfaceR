# Model downloads on the Hugging Face Hub

A snapshot of model metadata collected in 2022. Use
[`hf_search_models()`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)
to look up current models.

## Usage

``` r
models_with_downloads
```

## Format

A tibble with 55,524 rows and five columns.

- model:

  Model identifier on the Hub.

- downloads:

  Download count reported by the Hub when the data were collected.

- task:

  Pipeline tag for the model's main task, or `NA` if unavailable.

- sha:

  Git commit hash of the model repository revision.

- private:

  Logical flag indicating whether the repository was private.

## Source

The [Hugging Face Hub](https://huggingface.co/models) models API.

## Details

Each row represents one model ID. The snapshot includes models without a
task tag. Report how you handle those rows when calculating shares by
task. Downloads can include repeat activity by the same user. The live
search result calls the model identifier `model_id`.

## See also

[`vignette("offline-models", package = "huggingfaceR")`](https://farach.github.io/huggingfaceR/articles/offline-models.md)

## Examples

``` r
counts <- models_with_downloads$downloads
c(median = median(counts), mean = mean(counts))
#>   median     mean
#>    2.000 3588.271
sum(is.na(models_with_downloads$task))
#> [1] 18549
```
