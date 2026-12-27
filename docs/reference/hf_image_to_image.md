# Edit an Image with Fal AI via the Hugging Face Router

Apply one or more prompts to the same source image. Each non-missing
prompt submits a separate billed job. The client waits for each job in
turn.

## Usage

``` r
hf_image_to_image(
  image,
  prompt,
  output = NULL,
  seed = NULL,
  model = hf_default_model("image_to_image"),
  token = NULL,
  overwrite = FALSE,
  ...
)
```

## Arguments

- image:

  One image URL, local path or raw PNG vector.

- prompt:

  Character vector of prompts.

- output:

  Character path(s) or NULL. When NULL, files are written to temporary
  paths with an extension inferred from the response content type.

- seed:

  Integer or NULL. Optional random seed for reproducibility when the
  provider/model supports it.

- model:

  Hub ID with a live Fal AI image-to-image mapping.

- token:

  Character string or NULL. API token for authentication.

- overwrite:

  Logical. If TRUE, overwrite existing output files.

- ...:

  Additional model options, for example \`strength\` or \`image_size\`.

## Value

A tibble with prompt, path, content_type and image bytes.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_image_to_image("garden.png", "Show the garden in autumn.")
} # }
```
