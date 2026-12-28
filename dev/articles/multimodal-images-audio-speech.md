# Multimodal: Images, Audio, and Speech

``` r

library(huggingfaceR)
library(dplyr)
```

Run these examples individually. Hosted requests can incur charges, and
media files are sent to the selected provider.

## Transcribe interviews and podcasts

[`hf_transcribe()`](https://farach.github.io/huggingfaceR/dev/reference/hf_transcribe.md)
accepts a local audio path, URL, or raw vector and returns a tibble with
transcript text. The default model is `openai/whisper-large-v3-turbo`.
If you need word timing, request `return_timestamps = "word"` with
`api = "router"`. The task API can omit the final end time. The first
three entries below show each `word` with its `start` and `end` times in
seconds.

``` r

audio <- "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"

transcript <- hf_transcribe(audio, return_timestamps = "word", api = "router")
transcript$text
head(transcript$chunks[[1]], 3)
```

Transcripts are ordinary text, so you can pipe them into other package
features:

``` r

hf_extract(
  transcript$text,
  c(speaker_goal = "string", topic = "string"),
  max_tokens = 100
)
```

## Generate images

[`hf_text_to_image()`](https://farach.github.io/huggingfaceR/dev/reference/hf_text_to_image.md)
writes generated images to disk and also returns the raw bytes in a
list-column.

``` r

dir.create("figures", showWarnings = FALSE)

img <- hf_text_to_image(
  "a small red cube on a white background",
  output = "figures/multimodal-red-cube.jpg",
  seed = 1,
  num_inference_steps = 2,
  guidance_scale = 0,
  overwrite = TRUE
)

tibble::tibble(
  content_type = img$content_type,
  bytes = length(img$image[[1]]),
  file_exists = file.exists(img$path)
)
knitr::include_graphics("figures/multimodal-red-cube.jpg")
```

## Classify, caption, and detect objects

Image inputs can be URLs, local paths, or raw vectors. The examples
below use a widely used image from the MS COCO validation set.

``` r

image <- "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"

hf_classify_image(image, top_k = 3)

boxes <- hf_detect_objects(image, threshold = 0.5) |>
  filter(label == "cat")
```

Captioning uses a vision-capable chat model and may be subject to live
provider capacity. Run it when the model/provider is available:

``` r

hf_caption_image(image, max_tokens = 40, temperature = 0)
```

## Which detections passed the threshold?

``` r

boxes |>
  arrange(desc(score)) |>
  select(label, score, xmin, ymin, xmax, ymax)
```

Each row describes one candidate region with a score of at least 0.5. An
empty result means no cat box passed this filter. Multiple boxes can
cover the same animal. Check the coordinates against the source image
before counting animals.

## Text to speech

Hosted speech uses the router’s audio endpoint. Voice names and
supported formats depend on the model. To transcribe a local file
without copying its contents into R, select multipart transcription and
provide a language hint.

``` r

spoken <- hf_text_to_speech("The train leaves at noon.", voice = "af_heart")
stopifnot(file.exists(spoken$path))
heard <- hf_transcribe(spoken$path, api = "router", language = "en")
heard$text
```

## Classify a recording

Use [`hf_with_endpoint()` for a temporary
CPU](https://farach.github.io/huggingfaceR/dev/articles/dedicated-inference-endpoints.html#audio)
to serve `superb/wav2vec2-base-superb-ks` with the audio classification
task on an Intel Sapphire Rapids x4 CPU. At the tested rate of USD
0.134/hour, 15 billable minutes cost USD 0.0335. Check the displayed
price before creating the endpoint.

For a reusable deployment, get the HTTPS URL with
`hf_wait_endpoint("my-audio")$url` or copy it from your dashboard. Only
use a deployment you trust with your token and audio.

``` r

Sys.setenv(HF_AUDIO_ENDPOINT = trimws(readline("Audio endpoint URL: ")))
```

``` r

stopifnot(nzchar(Sys.getenv("HF_AUDIO_ENDPOINT")))
clip <- "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"
sounds <- hf_classify_audio(
  clip, model = "superb/wav2vec2-base-superb-ks", top_k = 2L,
  endpoint_url = Sys.getenv("HF_AUDIO_ENDPOINT")
)
sounds[c("label", "score")]
stopifnot(nrow(sounds) == 2L, all(is.finite(sounds$score)))
```

This keyword model ranks commands such as `up` and can return
`_unknown_`. Use
[`hf_transcribe()`](https://farach.github.io/huggingfaceR/dev/reference/hf_transcribe.md)
for the words spoken in the clip.

For a deployment you own, [pause or delete it from
R](https://farach.github.io/huggingfaceR/dev/articles/dedicated-inference-endpoints.html#shutdown)
and verify that it is paused or gone. Then clear the URL with
`Sys.unsetenv("HF_AUDIO_ENDPOINT")`. Clearing the URL alone leaves the
CPU running.

## Save a segmentation mask

Object detection gives bounding boxes. Segmentation identifies the
pixels in each region. Each `mask` is a raw vector you can write
directly to a file.

``` r

photo <- "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"
regions <- hf_segment_image(photo)
regions[c("label", "score")]
mask_file <- tempfile(fileext = ".png")
writeBin(regions$mask[[1]], mask_file)
file.size(mask_file)
```

## Fal AI images and video

The `:fal-ai` suffix selects Fal AI for images. Video jobs are billed on
submission and may continue after you interrupt R. The function waits
for each clip before starting the next.

``` r

lake <- hf_text_to_image(
  "A red canoe on a still lake", model = "black-forest-labs/FLUX.1-schnell:fal-ai"
)
sunset <- hf_image_to_image(lake$path, "Change the time of day to sunset.")
file.size(c(lake$path, sunset$path))
```

This separate example generates a video directly from a prompt. It does
not use the previous image. Check the provider’s price before running
it.

``` r

video <- hf_text_to_video("A canoe crossing a still lake", seed = 40)
video[c("path", "content_type")]
```
