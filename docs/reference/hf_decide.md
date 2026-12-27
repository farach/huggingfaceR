# Ask a Decision Model for Probabilities

Send several named questions about one text in a single System One call.

## Usage

``` r
hf_decide(
  state,
  questions,
  model = hf_default_model("decide"),
  token = NULL,
  endpoint_url = NULL,
  ...
)
```

## Arguments

- state:

  A single text to evaluate.

- questions:

  Named list of questions. Each has \`instructions\` and a \`type\` of
  \`"noul"\` (probability of yes), \`"choice"\` (named list of option
  descriptions in \`criteria\`) or \`"score"\` (ordered labels in
  \`criteria\`).

- model:

  Hub ID of a decision model, optionally with a provider suffix.

- token:

  Character string or NULL. API token for authentication.

- endpoint_url:

  Optional router base URL, with or without /v1.

- ...:

  Additional named System One request fields.

## Value

The decoded list with named \`answers\`, model and usage when supplied.

## See also

<https://huggingface.co/docs/inference-providers/guides/decision-models>

## Examples

``` r
if (FALSE) { # \dontrun{
result <- hf_decide("My shoes arrived two sizes too small.", list(
  exchange = list(type = "noul", instructions = "Is an exchange likely?")
))
result$answers$exchange$noul
} # }
```
