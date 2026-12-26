# Wait for a Dedicated Endpoint or Run a Temporary Deployment

`hf_wait_endpoint()` polls the management API without sending inference
requests. A timeout stops waiting and leaves the deployment unchanged.
`hf_with_endpoint()` creates a new deployment, waits for it, calls `fn`
and requests deletion on exit, including on errors and interrupts. It
checks the creation time before inference and deletion to avoid using a
replacement. A cleanup failure signals an error, or a warning if another
error is already being propagated. Check the dashboard after a process
crash, network failure or cleanup error.

## Usage

``` r
hf_wait_endpoint(
  name,
  state = "running",
  namespace = NULL,
  timeout = 600,
  poll_interval = 5,
  token = NULL
)

hf_with_endpoint(
  name,
  fn,
  ...,
  namespace = NULL,
  timeout = 600,
  poll_interval = 5,
  token = NULL,
  confirm = FALSE
)
```

## Arguments

- name:

  Endpoint name within the namespace.

- state:

  Desired state, one of `"running"`, `"paused"`, `"scaledToZero"` or
  `"deleted"`. The last checks for HTTP 404 in the specified namespace.

- namespace:

  User or organization that owns the endpoints. Defaults to the
  authenticated user, independently of `HF_BILL_TO`.

- timeout:

  Maximum seconds to wait for the requested state. Does not limit
  callback execution time or cap charges.

- poll_interval:

  Seconds between status checks.

- token:

  Hugging Face token with Inference Endpoints access.

- fn:

  Function that takes the running endpoint tibble as its argument.

- ...:

  Deployment settings forwarded to
  [`hf_create_endpoint()`](https://farach.github.io/huggingfaceR/dev/reference/hf_create_endpoint.md).

- confirm:

  Set to `TRUE` to authorize a remote change.

## Value

The endpoint tibble when ready, invisible `TRUE` when absent, or the
result of `fn` for a temporary endpoint.

## Examples

``` r
if (FALSE) { # \dontrun{
# Creates billable compute and deletes it when the function returns.
hf_with_endpoint(
  "temporary-audio", model = "superb/wav2vec2-base-superb-ks",
  task = "audio-classification", instance_type = "intel-spr",
  instance_size = "x4", max_hourly_usd = 0.14, confirm = TRUE,
  fn = function(ep) ep$state
)
} # }
```
