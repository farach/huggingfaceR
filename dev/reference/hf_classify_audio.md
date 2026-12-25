# Classify Audio with a Compatible Inference Endpoint

The Hub defines this task but currently lists no public providers for
it. Supply the model and a dedicated task endpoint.

## Usage

``` r
hf_classify_audio(
  audio,
  model,
  top_k = NULL,
  function_to_apply = NULL,
  token = NULL,
  endpoint_url = NULL,
  content_type = NULL,
  max_active = getOption("huggingfaceR.max_active", 1L)
)
```

## Arguments

- audio:

  Audio input: a local file path, URL, raw vector, or vector/list of
  paths/URLs.

- model:

  Hub ID of the deployed audio classification model.

- top_k:

  Optional maximum number of predictions per clip.

- function_to_apply:

  Score transformation, one of \`"sigmoid"\`, \`"softmax"\`, \`"none"\`
  or NULL for the model default.

- token:

  Character string or NULL. API token for authentication.

- endpoint_url:

  Character string or NULL. A custom Inference Endpoint URL.

- content_type:

  Character string or NULL. MIME type to use for raw audio inputs. Paths
  and URLs are inferred when possible.

- max_active:

  Integer. Maximum number of inputs to send at once. Default:
  \`getOption("huggingfaceR.max_active", 1)\`, which sends one input at
  a time. Larger values send inputs concurrently. This is faster for
  long vectors but spends provider credits and rate limits faster.
  Results keep input order, transient failures (HTTP 429 and 5xx) are
  retried a bounded number of times, and the first failing input stops
  the call with its error, as in sequential mode. Set
  \`options(huggingfaceR.max_active = 4)\` to change the default for
  every per-input function.

## Value

A tibble with audio, label and score.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_classify_audio("clip.wav", model = "org/audio", top_k = 2L,
                  endpoint_url = "https://example.org")
} # }
```
