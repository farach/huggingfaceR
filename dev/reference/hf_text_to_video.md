# Generate Video with Fal AI via the Hugging Face Router

Submit one job per non-missing prompt and wait for each clip before
submitting the next. Video generation is billed by the provider.
Submitted jobs may continue running if the client stops waiting. The
client does not retry job submission.

## Usage

``` r
hf_text_to_video(
  prompt,
  output = NULL,
  seed = NULL,
  model = hf_default_model("text_to_video"),
  token = NULL,
  overwrite = FALSE,
  ...
)
```

## Arguments

- prompt:

  Character vector of prompts.

- output:

  Character path(s) or NULL. When NULL, files are written to temporary
  paths with an extension inferred from the response content type.

- seed:

  Integer or NULL. Optional random seed for reproducibility when the
  provider/model supports it.

- model:

  Hub ID with a live Fal AI text-to-video mapping.

- token:

  Character string or NULL. API token for authentication.

- overwrite:

  Logical. If TRUE, overwrite existing output files.

- ...:

  Provider options, for example \`num_frames\` or \`guidance_scale\`.

## Value

A tibble with prompt, path, content_type and video bytes.

## Examples

``` r
if (FALSE) { # \dontrun{
clip <- hf_text_to_video("A sailboat crossing a quiet lake", seed = 7)
clip$path
} # }
```
