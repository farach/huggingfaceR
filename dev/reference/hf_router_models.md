# Browse Chat Models and Compare Providers

Fetch all chat models in one request, or inspect one model. Each row is
a model and provider pair. Optional metrics include tokens per second,
first-token latency in milliseconds, daily uptime percent, and prices in
USD per million tokens. Missing scalar measurements are NA. List columns
retain supported parameters, input and output modalities, and model
reasoning settings including supported efforts when available.

## Usage

``` r
hf_router_models(model_id = NULL, token = NULL)
```

## Arguments

- model_id:

  Optional Hub ID without a routing suffix.

- token:

  Optional Hugging Face token.

## Value

A tibble of provider capabilities and metrics.

## See also

[`hf_list_providers()`](https://farach.github.io/huggingfaceR/dev/reference/hf_list_providers.md),
<https://huggingface.co/docs/inference-providers/hub-api>

## Examples

``` r
if (FALSE) { # \dontrun{
models <- hf_router_models()
subset(models, status == "live" & supports_tools & context_length >= 32000)
} # }
```
