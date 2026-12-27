# Inference using a downloaded Hugging Face model or pipeline, or using the Inference API

If a model_id is provided, the Inference API will be used to make the
prediction. If you wish to download a model or pipeline rather than
running your predictions through the Inference API, download the model
with one of the hf_load\_\*\_model() or hf_load_pipeline() functions.

## Usage

``` r
hf_inference(
  model,
  payload,
  flatten = TRUE,
  use_gpu = FALSE,
  use_cache = FALSE,
  wait_for_model = FALSE,
  use_auth_token = NULL,
  stop_on_error = FALSE
)
```

## Arguments

- model:

  Either a downloaded model or pipeline from the Hugging Face Hub (using
  hf_load_pipeline()), or a model_id. Run hf_search_models(...) for
  model_ids.

- payload:

  The data to predict on. Use one of the hf\_\*\_payload() functions to
  create.

- flatten:

  Whether to flatten the results into a data frame. Default: TRUE
  (flatten the results)

- use_gpu, use_cache, wait_for_model:

  Legacy arguments retained for compatibility. Current hosted inference
  ignores them.

- use_auth_token:

  Optional bearer token. Defaults to HF_TOKEN, then
  HUGGING_FACE_HUB_TOKEN.

- stop_on_error:

  API Only - Whether to throw an error if an API error is encountered.
  Defaults to FALSE (do not throw error).

## Value

The results of the inference

## See also

<https://huggingface.co/docs/inference-providers>

## Examples

``` r
if (FALSE) { # \dontrun{
payload <- hf_text_classification_payload("I love R.")
hf_inference("distilbert-base-uncased-finetuned-sst-2-english", payload)
} # }
```
