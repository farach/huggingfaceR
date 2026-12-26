# Model downloads on the Hugging Face Hub

A snapshot of model metadata collected in 2022. Use
[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md)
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

## Examples

``` r
head(models_with_downloads[c("model", "downloads", "task")])
```
