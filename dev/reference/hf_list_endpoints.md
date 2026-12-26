# Inspect Dedicated Inference Endpoints and Hardware

List hardware prices and regional availability, list all deployments in
a namespace, or inspect an endpoint by name. These are read-only calls.
The endpoint URL is for inference, for example with
[`hf_embed()`](https://farach.github.io/huggingfaceR/dev/reference/hf_embed.md).

## Usage

``` r
hf_list_endpoints(namespace = NULL, token = NULL)

hf_get_endpoint(name, namespace = NULL, token = NULL)

hf_endpoint_hardware(namespace = NULL, token = NULL)
```

## Arguments

- namespace:

  User or organization that owns the endpoints. Defaults to the
  authenticated user, independently of `HF_BILL_TO`.

- token:

  Hugging Face token with Inference Endpoints access.

- name:

  Endpoint name within the namespace.

## Value

`hf_endpoint_hardware()` returns a tibble with one row per instance and
region, including `hourly_usd` per replica. `hf_list_endpoints()` and
`hf_get_endpoint()` return tibbles with one row per deployment,
including its state, URL, model and scaling settings.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_endpoint_hardware()
hf_list_endpoints()
hf_get_endpoint("my-audio")
} # }
```
