# Load a Transformers Model for a Specific Task

Load a Python model when you need direct access to its configuration or
weights. The active Python environment must have Transformers and a
compatible backend installed. The first call may download model files.

## Usage

``` r
hf_load_AutoModel_for_task(
  model_type = "AutoModelForSequenceClassification",
  model_id,
  use_auth_token = NULL
)
```

## Arguments

- model_type:

  Name of a Transformers AutoModel class that matches the task, such as
  `"AutoModelForQuestionAnswering"`.

- model_id:

  Hub model ID or local directory passed to `from_pretrained()`.

- use_auth_token:

  Optional read token passed as `token` to Transformers. Leave it as
  `NULL` to use the Python client's default authentication. For private
  models, obtain the value from `Sys.getenv("HF_TOKEN")` instead of
  storing it in source code.

## Value

A Python model object accessed through reticulate.

## See also

[`hf_load_pipeline()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_pipeline.md),
<https://huggingface.co/docs/transformers/model_doc/auto>

## Examples

``` r
if (FALSE) { # \dontrun{
model <- hf_load_AutoModel_for_task(
  model_type = "AutoModelForSequenceClassification",
  model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest"
)
model$config$num_labels
} # }
```
