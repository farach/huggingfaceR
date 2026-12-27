# Generate Text Embeddings

Generate dense vector representations (embeddings) for text using
transformer models. Useful for semantic similarity, clustering, and as
features for ML models. Vector inputs are sent in a single batched
Inference API request when possible, which is substantially faster than
one API request per text.

## Usage

``` r
hf_embed(
  text,
  model = hf_default_model("embed"),
  token = NULL,
  endpoint_url = NULL,
  ...,
  api = "auto",
  dimensions = NULL,
  encoding_format = NULL
)
```

## Arguments

- text:

  Character vector of text(s) to embed.

- model:

  Character string. Model ID from Hugging Face Hub. Default:
  "BAAI/bge-small-en-v1.5" (384-dim embeddings).

- token:

  Character string or NULL. API token for authentication.

- endpoint_url:

  Character string or NULL. A custom Inference Endpoint URL. When
  provided, requests are sent to this URL instead of the public
  Inference API. Use for models deployed on dedicated Inference
  Endpoints.

- ...:

  Reserved for future use.

- api:

  One of \`"auto"\`, \`"task"\` or \`"router"\`. Auto keeps the task
  format for dedicated endpoints and hf-inference models. It selects
  \`/v1/embeddings\` for other live providers or router-specific
  options. Use \`api = "router"\` to skip the provider lookup.

- dimensions:

  Optional positive integer output dimension for router models
  supporting shortened embeddings.

- encoding_format:

  Optional \`"float"\` or \`"base64"\` router encoding. Both yield
  numeric vectors. Base64 transports little-endian float32 values.

## Value

A tibble with columns: text, embedding (list-column of numeric vectors),
n_dims

## Examples

``` r
if (FALSE) { # \dontrun{
# Generate embeddings
embeddings <- hf_embed(c("Hello world", "Goodbye world"))

# Access embedding vectors
embeddings$embedding[[1]]  # First embedding vector
} # }
```
