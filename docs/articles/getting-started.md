# Getting Started with huggingfaceR

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidyr`](https://tidyr.tidyverse.org)`)`

## What is huggingfaceR?

Use huggingfaceR to search the Hub, load datasets, and call hosted
models from R. You can explore public metadata without a token or
Python. Most task helpers return tibbles.
[`hf_responses()`](https://farach.github.io/huggingfaceR/reference/hf_responses.md),
[`hf_messages()`](https://farach.github.io/huggingfaceR/reference/hf_responses.md)
and
[`hf_decide()`](https://farach.github.io/huggingfaceR/reference/hf_decide.md)
keep the original structure of the API response.

## Capability matrix

| Workflow | Start with | Returns |
|----|----|----|
| Sentiment and labels | [`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md), [`hf_classify_zero_shot()`](https://farach.github.io/huggingfaceR/reference/hf_classify_zero_shot.md) | one tibble row per text or label |
| Embeddings and search | [`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md), [`hf_similarity()`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md), [`hf_nearest_neighbors()`](https://farach.github.io/huggingfaceR/reference/hf_nearest_neighbors.md) | vectors, similarities, nearest rows |
| Chat and agents | [`hf_chat()`](https://farach.github.io/huggingfaceR/reference/hf_chat.md), [`hf_conversation()`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md), [`hf_tool()`](https://farach.github.io/huggingfaceR/reference/hf_tool.md) | assistant messages and tool calls |
| Structured extraction | [`hf_extract()`](https://farach.github.io/huggingfaceR/reference/hf_extract.md) | one tidy row per input with schema columns |
| Text tasks | [`hf_summarize()`](https://farach.github.io/huggingfaceR/reference/hf_summarize.md), [`hf_translate()`](https://farach.github.io/huggingfaceR/reference/hf_translate.md), [`hf_ner()`](https://farach.github.io/huggingfaceR/reference/hf_ner.md), [`hf_question_answer()`](https://farach.github.io/huggingfaceR/reference/hf_question_answer.md) | task-specific tidy columns |
| Multimodal | [`hf_transcribe()`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md), [`hf_text_to_image()`](https://farach.github.io/huggingfaceR/reference/hf_text_to_image.md), [`hf_classify_image()`](https://farach.github.io/huggingfaceR/reference/hf_classify_image.md) | transcripts, files/raw bytes, image labels |
| Hub workflows | [`hf_hub_download()`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md), [`hf_list_providers()`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md), [`hf_push_dataset()`](https://farach.github.io/huggingfaceR/reference/hf_push_dataset.md) | files, provider metadata, guarded uploads |

## Try the package offline

Use the [model download
walkthrough](https://farach.github.io/huggingfaceR/articles/offline-models.md)
to explore the bundled 2022 snapshot without signing in. The provider
lookup below uses public data. Hosted inference requires a token and can
incur charges.

## Installation

Choose one installation. The development site covers features that may
be absent from CRAN.

\
`# From CRAN`\
[`install.packages`](https://rdrr.io/r/utils/install.packages.html)`(``"huggingfaceR"``)`\
\
`# Development version`\
`# install.packages("devtools")`\
`# devtools::install_github("farach/huggingfaceR")`

## Check a model before calling it

Start with the default chat model. A Hub repository can exist even when
no provider serves it. Check for a live provider and compare context
limits before sending a prompt. Missing prices mean the provider did not
report a price.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`chat_model`` ``<-`` `[`hf_default_model`](https://farach.github.io/huggingfaceR/reference/hf_default_model.md)`(``"chat"``)`\
`routes`` ``<-`` `[`hf_router_models`](https://farach.github.io/huggingfaceR/reference/hf_router_models.md)`(``chat_model``)`\
[`subset`](https://rdrr.io/r/base/subset.html)`(``routes``, ``status`` ``==`` ``"live"``,`\
`       select ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``provider``, ``context_length``, ``input_price``, ``output_price``)``)`

For other tasks, use
[`hf_list_providers()`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md).
It also checks the Hub’s model mappings for tasks such as embeddings and
classification.

## Authentication

Hugging Face requires an API token for inference requests. To obtain
one:

1.  Create a free account at [huggingface.co](https://huggingface.co).
2.  Follow the [Hugging Face access tokens
    documentation](https://huggingface.co/docs/hub/security-tokens).
3.  For shared providers, grant **Make calls to Inference Providers**.
    For a dedicated deployment, grant permission to call Inference
    Endpoints. To create or change deployments from R, also grant
    permission to manage Inference Endpoints.

Inference can use credits. Check your [billing
settings](https://huggingface.co/settings/billing) and [Inference
Providers
pricing](https://huggingface.co/docs/inference-providers/pricing). Hub
search and public dataset reads do not use inference credits.

Then configure the token in R:

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
\
`# Skip this prompt if HF_TOKEN is already set.`\
[`hf_set_token`](https://farach.github.io/huggingfaceR/reference/hf_set_token.md)`(``)`\
\
`# Verify authentication`\
[`hf_whoami`](https://farach.github.io/huggingfaceR/reference/hf_whoami.md)`(``)``$``token_role`\
[`hf_get_credits`](https://farach.github.io/huggingfaceR/reference/hf_get_credits.md)`(``)``$``balanceUsd`

The prompt sets the token for this session. To reuse it across sessions,
set `HF_TOKEN` in your R environment. The package also recognizes the
legacy variable `HUGGING_FACE_HUB_TOKEN`.

### When you need a dedicated endpoint

If no provider serves your model or supports the options you need, you
can rent a replica. First check prices and deployments without starting
any hardware.

\
`hardware`` ``<-`` `[`hf_endpoint_hardware`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)`\
[`subset`](https://rdrr.io/r/base/subset.html)`(``hardware``, ``region`` ``==`` ``"us"`` ``&`` ``instance_type`` ``==`` ``"intel-spr"``)`\
[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)`

Use
[`hf_with_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)
for a temporary deployment. It runs your function and deletes the
endpoint on exit. For a reusable deployment, use
[`hf_create_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_create_endpoint.md)
and pause or delete it when finished. Remote changes require
`confirm = TRUE`. Specify `namespace` when deploying for an
organization. See the [dedicated endpoint
guide](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.md)
for the cost calculator, examples and shutdown checks.

### Organization billing for shared providers

If you belong to a Team or Enterprise organization and want usage billed
to the organization rather than to you personally, set `HF_BILL_TO`:

\
[`Sys.setenv`](https://rdrr.io/r/base/Sys.setenv.html)`(``HF_BILL_TO ``=`` ``"my-org"``)`

## Quick Tour

### Classify Text

Assign labels to text using pre-trained classifiers. The default model
performs sentiment analysis, but you can supply any classification model
available on the Hugging Face Inference API. Not all models on the Hub
support serverless inference — use `hf_check_inference(model_id)` to
verify.

\
`# Sentiment analysis`\
[`hf_classify`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)`(``"I love using R for data science!"``)`\
\
`# Zero-shot classification with custom labels (no training needed)`\
[`hf_classify_zero_shot`](https://farach.github.io/huggingfaceR/reference/hf_classify_zero_shot.md)`(`\
`  ``"NASA launches new Mars rover"``,`\
`  labels ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"science"``, ``"politics"``, ``"sports"``, ``"entertainment"``)`\
`)`

### Generate Embeddings

Convert text into dense numeric vectors that capture semantic meaning.
Similar texts produce similar vectors.

\
`sentences`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"The cat sat on the mat"``,`\
`  ``"A feline rested on the rug"``,`\
`  ``"The dog played in the park"`\
`)`\
\
`embeddings`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(``sentences``)`\
`embeddings`\
\
`# Compute pairwise cosine similarity`\
[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``embeddings``)`

### Chat with a Language Model

Interact with open-source large language models through a simple
interface.

\
`# Single question`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(``"What is the tidyverse?"``, max_tokens ``=`` ``60``)`\
\
`# Guide the model with a system prompt`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Explain logistic regression in two sentences."``,`\
`  system ``=`` ``"You are a statistics instructor. Use plain language."``,`\
`  max_tokens ``=`` ``80`\
`)`

### Explore the Hub

Search for models and load datasets directly into R without leaving your
session.

\
`# Find popular text classification models`\
[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``task ``=`` ``"text-classification"``, limit ``=`` ``5``)`\
\
`# Load dataset rows into a tibble`\
`imdb`` ``<-`` `[`hf_load_dataset`](https://farach.github.io/huggingfaceR/reference/hf_load_dataset.md)`(``"imdb"``, split ``=`` ``"train"``, limit ``=`` ``100``)`\
[`head`](https://rdrr.io/r/utils/head.html)`(``imdb``)`

### Extract Structured Data

Extract candidate fields and verify them against the source text.

\
[`hf_extract`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)`(`\
`  ``"Amelie is a chef in Paris who mentions burnout."``,`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``name ``=`` ``"string"``, occupation ``=`` ``"string"``, city ``=`` ``"string"``, theme ``=`` ``"string"``)`\
`)`

### Work with Images and Audio

\
`audio`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
`image`` ``<-`` ``"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"`\
\
`transcript`` ``<-`` `[`hf_transcribe`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)`(``audio``, return_timestamps ``=`` ``"word"``, api ``=`` ``"router"``)`\
[`substr`](https://rdrr.io/r/base/substr.html)`(``transcript``$``text``, ``1``, ``120``)`\
\
[`hf_classify_image`](https://farach.github.io/huggingfaceR/reference/hf_classify_image.md)`(``image``, top_k ``=`` ``3``)`\
[`hf_detect_objects`](https://farach.github.io/huggingfaceR/reference/hf_detect_objects.md)`(``image``, threshold ``=`` ``0.5``)`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``label`` ``==`` ``"cat"``)`

## Working with Data Frames

[`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)
returns one prediction per review here. Keep the review ID when you
unpack the result so you can inspect each label.

\
`reviews`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
\
`  product_id ``=`` ``1``:``5``,`\
`  review ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    ``"Excellent quality, highly recommend!"``,`\
`    ``"Broke after one week of use"``,`\
`    ``"Good value for the price"``,`\
`    ``"Disappointing, not as advertised"``,`\
`    ``"Love it! Will buy again"`\
`  ``)`\
`)`\
\
`# Add sentiment scores`\
`reviews`` ``|>`\
`  `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``sentiment ``=`` `[`hf_classify`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)`(``review``)``)`` ``|>`\
`  `[`unnest`](https://tidyr.tidyverse.org/reference/unnest.html)`(``sentiment``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``product_id``, ``review``, ``label``, ``score``)`

## Next Steps

For more examples, see the following vignettes:

- [Text Classification and Zero-Shot
  Labeling](https://farach.github.io/huggingfaceR/articles/text-classification.md)
  – sentiment analysis, custom categories, and data frame workflows.
- [Embeddings, Similarity, and Semantic
  Search](https://farach.github.io/huggingfaceR/articles/embeddings-and-similarity.md)
  – vector representations, cosine similarity and checks on cluster
  membership.
- [Chat, Conversations, and Text
  Generation](https://farach.github.io/huggingfaceR/articles/llm-chat-and-generation.md)
  – LLM interaction patterns, multi-turn conversations, and fill-mask.
- [Structured Extraction and Tool
  Calling](https://farach.github.io/huggingfaceR/articles/structured-extraction-and-tools.md)
  – JSON-schema extraction, streaming, and R-backed tool calls.
- [Multimodal: Images, Audio, and
  Speech](https://farach.github.io/huggingfaceR/articles/multimodal-images-audio-speech.md)
  – transcription, image generation, captioning, and object detection.
- [Hub Discovery, Datasets, and Tidymodels
  Integration](https://farach.github.io/huggingfaceR/articles/hub-datasets-and-modeling.md)
  – searching models, loading data, and building ML pipelines with
  embeddings.
- [Working with the Hub: Download, Upload, and
  Share](https://farach.github.io/huggingfaceR/articles/hub-download-upload-share.md)
  – file downloads, provider metadata, and guarded repository writes.
- [Analyzing the Anthropic Economic
  Index](https://farach.github.io/huggingfaceR/articles/anthropic-economic-index.md)
  – compare published shares within a single month and request hierarchy
  level.
- [GDPval](https://farach.github.io/huggingfaceR/articles/openai-gdpval-benchmark.md)
  covers reference files and rubrics.

**For production workloads:** The classification and embeddings
vignettes cover batch processing functions
([`hf_embed_batch()`](https://farach.github.io/huggingfaceR/reference/hf_embed_batch.md),
[`hf_classify_batch()`](https://farach.github.io/huggingfaceR/reference/hf_classify_batch.md),
etc.) that use parallel requests and disk checkpointing for processing
thousands of texts efficiently.

## Using Dedicated Inference Endpoints

By default, huggingfaceR sends requests through the Hugging Face router
to Inference Providers. Task functions such as
[`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)
and
[`hf_summarize()`](https://farach.github.io/huggingfaceR/reference/hf_summarize.md)
use the first-party `hf-inference` provider, which has focused on
CPU-friendly models since July 2025. Chat and generation use the router.
Embeddings can use either route. Set `api = "router"` in
[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)
to choose the versioned embeddings API directly. If you need a model
that no provider serves, or you need dedicated capacity for production
workloads, you can deploy a [Dedicated Inference
Endpoint](https://huggingface.co/docs/inference-endpoints) and point
huggingfaceR at it with the `endpoint_url` parameter.

\
`# Check whether an Inference Provider serves the model`\
[`hf_check_inference`](https://farach.github.io/huggingfaceR/reference/hf_check_inference.md)`(``"my-org/my-custom-model"``)`\
\
`# If not, deploy a Dedicated Endpoint on huggingface.co/inference-endpoints,`\
`# then pass its URL to a compatible function:`\
[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(`\
`  ``"Embed this with my dedicated endpoint"``,`\
`  model ``=`` ``"my-org/my-custom-model"``,`\
`  endpoint_url ``=`` ``"https://my-endpoint-id.us-east-1.aws.endpoints.huggingface.cloud"`\
`)`\
\
[`hf_classify`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)`(`\
`  ``"Classify with a private model"``,`\
`  model ``=`` ``"my-org/my-classifier"``,`\
`  endpoint_url ``=`` ``"https://my-endpoint-id.us-east-1.aws.endpoints.huggingface.cloud"`\
`)`\
\
`# Chat and generate also support endpoint_url`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Hello from my dedicated endpoint!"``,`\
`  model ``=`` ``"my-org/my-llm"``,`\
`  endpoint_url ``=`` ``"https://my-endpoint-id.us-east-1.aws.endpoints.huggingface.cloud"`\
`)`

Check the function’s help page for the expected endpoint format.
[`hf_embed_batch()`](https://farach.github.io/huggingfaceR/reference/hf_embed_batch.md)
and
[`hf_classify_batch()`](https://farach.github.io/huggingfaceR/reference/hf_classify_batch.md)
also accept `endpoint_url`.

## Additional Resources

- [Hugging Face Inference Providers
  documentation](https://huggingface.co/docs/inference-providers)
- [Hugging Face Inference
  Endpoints](https://huggingface.co/docs/inference-endpoints)
- [Hugging Face Model Hub](https://huggingface.co/models)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [Report issues on
  GitHub](https://github.com/farach/huggingfaceR/issues)
