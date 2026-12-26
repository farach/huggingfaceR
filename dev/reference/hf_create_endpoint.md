# Create or Resize a Dedicated Inference Endpoint

Creating an endpoint can start billing immediately. Updating its scaling
can change the cost. Both operations are asynchronous. Use
[`hf_wait_endpoint()`](https://farach.github.io/huggingfaceR/dev/reference/hf_wait_endpoint.md)
to wait for readiness or
[`hf_with_endpoint()`](https://farach.github.io/huggingfaceR/dev/reference/hf_wait_endpoint.md)
for a temporary deployment. No management function uses `HF_BILL_TO`.

## Usage

``` r
hf_create_endpoint(
  name,
  model,
  task,
  instance_type,
  instance_size,
  namespace = NULL,
  region = "us",
  type = "private",
  framework = "pytorch",
  revision = NULL,
  image = NULL,
  env = NULL,
  min_replica = 0L,
  max_replica = 1L,
  scale_to_zero_timeout = if (min_replica == 0) 15L,
  max_hourly_usd = NULL,
  token = NULL,
  confirm = FALSE
)

hf_update_endpoint(
  name,
  min_replica = NULL,
  max_replica = NULL,
  scale_to_zero_timeout = NULL,
  namespace = NULL,
  token = NULL,
  confirm = FALSE
)
```

## Arguments

- name:

  Endpoint name within the namespace.

- model:

  Model repository ID on the Hub.

- task:

  Inference task, e.g. `"audio-classification"`.

- instance_type, instance_size:

  Hardware identifiers from
  [`hf_endpoint_hardware()`](https://farach.github.io/huggingfaceR/dev/reference/hf_list_endpoints.md).

- namespace:

  User or organization that owns the endpoints. Defaults to the
  authenticated user, independently of `HF_BILL_TO`.

- region:

  Geographic region from the hardware catalog.

- type:

  Access level, one of `"private"` (default), `"authenticated"` or
  `"public"`. Authenticated access can include other Hugging Face users.

- framework:

  Model framework, usually `"pytorch"`.

- revision:

  Optional model commit SHA or branch.

- image:

  Optional named list specifying one serving engine, e.g.
  `list(tei = list(url = "ghcr.io/huggingface/text-embeddings-inference:89-1.10"))`.
  The default uses Hugging Face's Transformers container.

- env:

  Optional named list of strings for the server environment. Use only
  nonsecret values.

- min_replica, max_replica:

  Minimum and maximum replicas. Updates leave unspecified settings
  unchanged.

- scale_to_zero_timeout:

  Minutes of inactivity before scaling to zero (15 to 2880). Requires a
  minimum of zero replicas.

- max_hourly_usd:

  Optional guard on the quoted USD rate per replica times `max_replica`
  at creation. This does not limit total spending, future rate changes
  or subsequent updates.

- token:

  Hugging Face token with Inference Endpoints access.

- confirm:

  Set to `TRUE` to authorize a remote change.

## Value

A one-row tibble with the endpoint's current state and settings.

## Examples

``` r
if (FALSE) { # \dontrun{
# Requires permission to manage Inference Endpoints. Compute is billed.
ep <- hf_create_endpoint(
  "my-audio", "superb/wav2vec2-base-superb-ks", "audio-classification",
  "intel-spr", "x4", max_hourly_usd = 0.14, confirm = TRUE
)
hf_update_endpoint(ep$name, scale_to_zero_timeout = 20L, confirm = TRUE)
hf_delete_endpoint(ep$name, confirm = TRUE)
} # }
```
