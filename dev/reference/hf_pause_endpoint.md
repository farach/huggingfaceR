# Pause, Resume, Scale to Zero or Delete a Dedicated Endpoint

A paused endpoint requires an explicit resume. A scaled-to-zero endpoint
can restart on the next inference request. Resuming starts billable
compute. Deleting permanently removes the configuration and logs.

## Usage

``` r
hf_pause_endpoint(name, namespace = NULL, token = NULL, confirm = FALSE)

hf_resume_endpoint(name, namespace = NULL, token = NULL, confirm = FALSE)

hf_scale_endpoint_to_zero(
  name,
  namespace = NULL,
  token = NULL,
  confirm = FALSE
)

hf_delete_endpoint(name, namespace = NULL, token = NULL, confirm = FALSE)
```

## Arguments

- name:

  Endpoint name within the namespace.

- namespace:

  User or organization that owns the endpoints. Defaults to the
  authenticated user, independently of `HF_BILL_TO`.

- token:

  Hugging Face token with Inference Endpoints access.

- confirm:

  Set to `TRUE` to authorize a remote change.

## Value

The current one-row endpoint tibble, or invisible `TRUE` after a
successful delete request. Use
[`hf_wait_endpoint()`](https://farach.github.io/huggingfaceR/dev/reference/hf_wait_endpoint.md)
to verify completion.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_pause_endpoint("my-audio", confirm = TRUE)
hf_wait_endpoint("my-audio", state = "paused")
hf_resume_endpoint("my-audio", confirm = TRUE)
hf_wait_endpoint("my-audio")
hf_scale_endpoint_to_zero("my-audio", confirm = TRUE)
hf_delete_endpoint("my-audio", confirm = TRUE)
hf_wait_endpoint("my-audio", state = "deleted")
} # }
```
