# Segment an Image

Request labels, scores and masks from a segmentation model.

## Usage

``` r
hf_segment_image(
  image,
  model = hf_default_model("segment_image"),
  subtask = NULL,
  threshold = NULL,
  mask_threshold = NULL,
  overlap_mask_area_threshold = NULL,
  token = NULL,
  endpoint_url = NULL,
  content_type = NULL,
  max_active = getOption("huggingfaceR.max_active", 1L)
)
```

## Arguments

- image:

  Image input: a local file path, URL, raw vector, or vector/list of
  paths/URLs.

- model:

  Hub ID of a segmentation model.

- subtask:

  Optional \`"instance"\`, \`"panoptic"\` or \`"semantic"\`
  segmentation.

- threshold, mask_threshold, overlap_mask_area_threshold:

  Optional model thresholds for confidence, mask binarization or
  removing small regions.

- token:

  Character string or NULL. API token for authentication.

- endpoint_url:

  Character string or NULL. A custom Inference Endpoint URL.

- content_type:

  Character string or NULL. MIME type to use for raw image inputs. Paths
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

A tibble with image, label, score and a list of decoded mask bytes.

## Examples

``` r
if (FALSE) { # \dontrun{
parts <- hf_segment_image("park.png")
writeBin(parts$mask[[1]], "mask.png")
} # }
```
