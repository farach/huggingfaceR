# Multimodal: Images, Audio, and Speech

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`

Run these examples individually. Hosted requests can incur charges, and
media files are sent to the selected provider.

## Transcribe interviews and podcasts

[`hf_transcribe()`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)
accepts a local audio path, URL, or raw vector and returns a tibble with
transcript text. The default model is `openai/whisper-large-v3-turbo`.
If you need word timing, request `return_timestamps = "word"` with
`api = "router"`. The task API can omit the final end time. The first
three entries below show each `word` with its `start` and `end` times in
seconds.

\
`audio`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
\
`transcript`` ``<-`` `[`hf_transcribe`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)`(``audio``, return_timestamps ``=`` ``"word"``, api ``=`` ``"router"``)`\
`transcript``$``text`\
[`head`](https://rdrr.io/r/utils/head.html)`(``transcript``$``chunks``[[``1``]``]``, ``3``)`

Transcripts are ordinary text, so you can pipe them into other package
features:

\
[`hf_extract`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)`(`\
`  ``transcript``$``text``,`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``speaker_goal ``=`` ``"string"``, topic ``=`` ``"string"``)``,`\
`  max_tokens ``=`` ``100`\
`)`

## Generate images

[`hf_text_to_image()`](https://farach.github.io/huggingfaceR/reference/hf_text_to_image.md)
writes generated images to disk and also returns the raw bytes in a
list-column.

\
[`dir.create`](https://rdrr.io/r/base/files2.html)`(``"figures"``, showWarnings ``=`` ``FALSE``)`\
\
`img`` ``<-`` `[`hf_text_to_image`](https://farach.github.io/huggingfaceR/reference/hf_text_to_image.md)`(`\
`  ``"a small red cube on a white background"``,`\
`  output ``=`` ``"figures/multimodal-red-cube.jpg"``,`\
`  seed ``=`` ``1``,`\
`  num_inference_steps ``=`` ``2``,`\
`  guidance_scale ``=`` ``0``,`\
`  overwrite ``=`` ``TRUE`\
`)`\
\
`tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  content_type ``=`` ``img``$``content_type``,`\
`  bytes ``=`` `[`length`](https://rdrr.io/r/base/length.html)`(``img``$``image``[[``1``]``]``)``,`\
`  file_exists ``=`` `[`file.exists`](https://rdrr.io/r/base/files.html)`(``img``$``path``)`\
`)`\
`knitr``::`[`include_graphics`](https://rdrr.io/pkg/knitr/man/include_graphics.html)`(``"figures/multimodal-red-cube.jpg"``)`

## Classify, caption, and detect objects

Image inputs can be URLs, local paths, or raw vectors. The examples
below use a widely used image from the MS COCO validation set.

\
`image`` ``<-`` ``"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"`\
\
[`hf_classify_image`](https://farach.github.io/huggingfaceR/reference/hf_classify_image.md)`(``image``, top_k ``=`` ``3``)`\
\
`boxes`` ``<-`` `[`hf_detect_objects`](https://farach.github.io/huggingfaceR/reference/hf_detect_objects.md)`(``image``, threshold ``=`` ``0.5``)`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``label`` ``==`` ``"cat"``)`

Captioning uses a vision-capable chat model and may be subject to live
provider capacity. Run it when the model/provider is available:

\
[`hf_caption_image`](https://farach.github.io/huggingfaceR/reference/hf_caption_image.md)`(``image``, max_tokens ``=`` ``40``, temperature ``=`` ``0``)`

## Which detections passed the threshold?

\
`boxes`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(`[`desc`](https://dplyr.tidyverse.org/reference/desc.html)`(``score``)``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``label``, ``score``, ``xmin``, ``ymin``, ``xmax``, ``ymax``)`

Each row describes one candidate region with a score of at least 0.5. An
empty result means no cat box passed this filter. Multiple boxes can
cover the same animal. Check the coordinates against the source image
before counting animals.

## Text to speech

Hosted speech uses the router’s audio endpoint. Voice names and
supported formats depend on the model. To transcribe a local file
without copying its contents into R, select multipart transcription and
provide a language hint.

\
`spoken`` ``<-`` `[`hf_text_to_speech`](https://farach.github.io/huggingfaceR/reference/hf_text_to_speech.md)`(``"The train leaves at noon."``, voice ``=`` ``"af_heart"``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`file.exists`](https://rdrr.io/r/base/files.html)`(``spoken``$``path``)``)`\
`heard`` ``<-`` `[`hf_transcribe`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)`(``spoken``$``path``, api ``=`` ``"router"``, language ``=`` ``"en"``)`\
`heard``$``text`

## Classify a recording

Use [`hf_with_endpoint()` for a temporary
CPU](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html#audio)
to serve `superb/wav2vec2-base-superb-ks` with the audio classification
task on an Intel Sapphire Rapids x4 CPU. At the tested rate of USD
0.134/hour, 15 billable minutes cost USD 0.0335. Check the displayed
price before creating the endpoint.

For a reusable deployment, get the HTTPS URL with
`hf_wait_endpoint("my-audio")$url` or copy it from your dashboard. Only
use a deployment you trust with your token and audio.

\
[`Sys.setenv`](https://rdrr.io/r/base/Sys.setenv.html)`(``HF_AUDIO_ENDPOINT ``=`` `[`trimws`](https://rdrr.io/r/base/trimws.html)`(`[`readline`](https://rdrr.io/r/base/readline.html)`(``"Audio endpoint URL: "``)``)``)`

\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nzchar`](https://rdrr.io/r/base/nchar.html)`(`[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_AUDIO_ENDPOINT"``)``)``)`\
`clip`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
`sounds`` ``<-`` `[`hf_classify_audio`](https://farach.github.io/huggingfaceR/reference/hf_classify_audio.md)`(`\
`  ``clip``, model ``=`` ``"superb/wav2vec2-base-superb-ks"``, top_k ``=`` ``2L``,`\
`  endpoint_url ``=`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_AUDIO_ENDPOINT"``)`\
`)`\
`sounds``[`[`c`](https://rdrr.io/r/base/c.html)`(``"label"``, ``"score"``)``]`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``sounds``)`` ``==`` ``2L``, `[`all`](https://rdrr.io/r/base/all.html)`(`[`is.finite`](https://rdrr.io/r/base/is.finite.html)`(``sounds``$``score``)``)``)`

This keyword model ranks commands such as `up` and can return
`_unknown_`. Use
[`hf_transcribe()`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)
for the words spoken in the clip.

For a deployment you own, [pause or delete it from
R](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html#shutdown)
and verify that it is paused or gone. Then clear the URL with
`Sys.unsetenv("HF_AUDIO_ENDPOINT")`. Clearing the URL alone leaves the
CPU running.

## Save a segmentation mask

Object detection gives bounding boxes. Segmentation identifies the
pixels in each region. Each `mask` is a raw vector you can write
directly to a file.

\
`photo`` ``<-`` ``"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"`\
`regions`` ``<-`` `[`hf_segment_image`](https://farach.github.io/huggingfaceR/reference/hf_segment_image.md)`(``photo``)`\
`regions``[`[`c`](https://rdrr.io/r/base/c.html)`(``"label"``, ``"score"``)``]`\
`mask_file`` ``<-`` `[`tempfile`](https://rdrr.io/r/base/tempfile.html)`(``fileext ``=`` ``".png"``)`\
[`writeBin`](https://rdrr.io/r/base/readBin.html)`(``regions``$``mask``[[``1``]``]``, ``mask_file``)`\
[`file.size`](https://rdrr.io/r/base/file.info.html)`(``mask_file``)`

## Fal AI images and video

The `:fal-ai` suffix selects Fal AI for images. Video jobs are billed on
submission and may continue after you interrupt R. The function waits
for each clip before starting the next.

\
`lake`` ``<-`` `[`hf_text_to_image`](https://farach.github.io/huggingfaceR/reference/hf_text_to_image.md)`(`\
`  ``"A red canoe on a still lake"``, model ``=`` ``"black-forest-labs/FLUX.1-schnell:fal-ai"`\
`)`\
`sunset`` ``<-`` `[`hf_image_to_image`](https://farach.github.io/huggingfaceR/reference/hf_image_to_image.md)`(``lake``$``path``, ``"Change the time of day to sunset."``)`\
[`file.size`](https://rdrr.io/r/base/file.info.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``lake``$``path``, ``sunset``$``path``)``)`

This separate example generates a video directly from a prompt. It does
not use the previous image. Check the provider’s price before running
it.

\
`video`` ``<-`` `[`hf_text_to_video`](https://farach.github.io/huggingfaceR/reference/hf_text_to_video.md)`(``"A canoe crossing a still lake"``, seed ``=`` ``40``)`\
`video``[`[`c`](https://rdrr.io/r/base/c.html)`(``"path"``, ``"content_type"``)``]`
