# huggingfaceR

Search the [Hugging Face Hub](https://huggingface.co), load datasets,
and run models from R. The hosted APIs work without Python. [Local
models](https://farach.github.io/huggingfaceR/articles/local-models.html)
use Python through `reticulate`.

## Installation

\
[`install.packages`](https://rdrr.io/r/utils/install.packages.html)`(``"huggingfaceR"``)`

## Start offline

The package includes download counts for 55,524 models from 2022. How
different were the typical model and the average? Try this without a
token.

\
`counts`` ``<-`` ``huggingfaceR``::`[`models_with_downloads`](https://farach.github.io/huggingfaceR/reference/models_with_downloads.md)`$``downloads`\
[`round`](https://rdrr.io/r/base/Round.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``median ``=`` `[`median`](https://rdrr.io/r/stats/median.html)`(``counts``)``, mean ``=`` `[`mean`](https://rdrr.io/r/base/mean.html)`(``counts``)``)``)`\
`#> median   mean`\
`#>      2   3588`\
[`round`](https://rdrr.io/r/base/Round.html)`(``100`` ``*`` `[`sum`](https://rdrr.io/r/base/sum.html)`(`[`head`](https://rdrr.io/r/utils/head.html)`(`[`sort`](https://rdrr.io/r/base/sort.html)`(``counts``, decreasing ``=`` ``TRUE``)``, ``10``)``)`` ``/`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``counts``)``, ``1``)`\
`#> [1] 44.7`

The top ten models accounted for 44.7% of the recorded downloads. That
helps explain why the mean is so much higher than the median. Open
[`vignette("offline-models", package = "huggingfaceR")`](https://farach.github.io/huggingfaceR/articles/offline-models.md)
to see how missing task tags change the share of models in each
category.

## Find a model or a dataset tag without Python

To check a model ID, use
[`hf_list_models()`](https://farach.github.io/huggingfaceR/reference/hf_list_models.md).
Its `model` column contains repository IDs. To look up a dataset tag
used by model authors, use
[`hf_list_datasets()`](https://farach.github.io/huggingfaceR/reference/hf_list_datasets.md).
Both calls read public Hub metadata.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`ids`` ``<-`` `[`hf_list_models`](https://farach.github.io/huggingfaceR/reference/hf_list_models.md)`(``"^distilbert/distilbert-base-uncased$"``)`\
`ids``$``model`\
`imdb_tags`` ``<-`` `[`hf_list_datasets`](https://farach.github.io/huggingfaceR/reference/hf_list_datasets.md)`(``"imdb"``)`\
`imdb_tags`

Keep the `dataset:` prefix when filtering models by tag. For dataset
repositories, use `hf_search_datasets(search = "imdb", limit = 5)`. The
[Hub
guide](https://farach.github.io/huggingfaceR/articles/hub-datasets-and-modeling.html)
also covers authors, languages, libraries and licenses.

## Try a public dataset

No token is needed for this example. Check which IMDb splits exist, then
load the first five training labels without converting the review text.
These rows show the format. Use the full split to estimate class shares.
The `.dataset` and `.split` columns identify where each row came from.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`imdb_id`` ``<-`` ``"stanfordnlp/imdb"`\
[`hf_dataset_splits`](https://farach.github.io/huggingfaceR/reference/hf_dataset_size.md)`(``imdb_id``)`\
`labels`` ``<-`` `[`hf_load_dataset`](https://farach.github.io/huggingfaceR/reference/hf_load_dataset.md)`(``imdb_id``, split ``=`` ``"train"``, columns ``=`` ``"label"``, limit ``=`` ``5``)`\
[`table`](https://rdrr.io/r/base/table.html)`(``labels``$``label``)`

Use the [dataset
guide](https://farach.github.io/huggingfaceR/articles/hub-datasets-and-modeling.html)
to check download sizes, list Parquet files, or read Croissant metadata.

## Choose a provider

A model on the Hub may have several providers or none. Compare live
providers that support tools and at least 32,000 tokens of context. The
catalog is public. Each row represents a model and provider pair.

\
`providers`` ``<-`` `[`hf_router_models`](https://farach.github.io/huggingfaceR/reference/hf_router_models.md)`(``)`\
`candidates`` ``<-`` `[`subset`](https://rdrr.io/r/base/subset.html)`(``providers``, ``status`` ``==`` ``"live"`` ``&`` ``supports_tools`` ``&`\
`                       ``context_length`` ``>=`` ``32000``)`\
[`head`](https://rdrr.io/r/utils/head.html)`(``candidates``[`[`c`](https://rdrr.io/r/base/c.html)`(``"model_id"``, ``"provider"``, ``"context_length"``)``]``, ``3``)`

## Set up inference

For shared providers, create a
[token](https://huggingface.co/docs/hub/security-tokens) with **Make
calls to Inference Providers** permission. For a [dedicated
endpoint](#dedicated-inference-endpoints), grant permission to call
Inference Endpoints and, for deployment from R, to manage them. Set
`HF_TOKEN` in your R environment or call
[`hf_set_token()`](https://farach.github.io/huggingfaceR/reference/hf_set_token.md)
for the current session. The package also reads
`HUGGING_FACE_HUB_TOKEN`. Check [inference
pricing](https://huggingface.co/docs/inference-providers/pricing) before
running the model examples. The following calls only read account data.

\
[`hf_whoami`](https://farach.github.io/huggingfaceR/reference/hf_whoami.md)`(``)``$``token_role`\
`credits`` ``<-`` `[`hf_get_credits`](https://farach.github.io/huggingfaceR/reference/hf_get_credits.md)`(``)`\
`credits``$``balanceUsd`

## Inspect a chat response

The [router](https://huggingface.co/docs/inference-providers/routing)
weighs price, speed and reliability. Append `:fastest` to prioritize
throughput or `:cheapest` to prioritize price. A named provider disables
failover. Use `details = TRUE` to check why generation stopped and how
many tokens the provider reported.

\
`answer`` ``<-`` `[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"What is a factor in R? Answer in one sentence."``,`\
`  model ``=`` `[`paste0`](https://rdrr.io/r/base/paste.html)`(`[`hf_default_model`](https://farach.github.io/huggingfaceR/reference/hf_default_model.md)`(``"chat"``)``, ``":fastest"``)``,`\
`  max_tokens ``=`` ``60``, details ``=`` ``TRUE`\
`)`\
`answer``[`[`c`](https://rdrr.io/r/base/c.html)`(``"content"``, ``"finish_reason"``)``]`\
`answer``$``usage``[[``1``]``]`

For native response objects and streamed events, see [Responses and
Messages](https://farach.github.io/huggingfaceR/articles/llm-chat-and-generation.html).
For a probability instead of generated text, ask a decision model a
yes-or-no question. The model’s estimate is between 0 and 1.

\
`ticket`` ``<-`` `[`hf_decide`](https://farach.github.io/huggingfaceR/reference/hf_decide.md)`(``"My order arrived with a cracked screen."``, `[`list`](https://rdrr.io/r/base/list.html)`(`\
`  damage ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``type ``=`` ``"noul"``, instructions ``=`` ``"Does the customer report damage?"``)`\
`)``)`\
`ticket``$``answers``$``damage``$``noul`

## Text Classification

\
`# Sentiment analysis`\
[`hf_classify`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)`(``"I love using R for data science!"``)`\
\
`# Zero-shot classification with custom labels`\
[`hf_classify_zero_shot`](https://farach.github.io/huggingfaceR/reference/hf_classify_zero_shot.md)`(`\
`  ``"I just bought a new laptop for coding"``,`\
`  labels ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"technology"``, ``"sports"``, ``"politics"``, ``"food"``)`\
`)`

## Embeddings and Similarity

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
[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``embeddings``)`

For a model served through the embeddings API, batch texts in one
request. The result keeps the input order, including missing rows.

\
`vectors`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``"late delivery"``, ``NA``, ``"package arrived late"``)``,`\
`  model ``=`` ``"Qwen/Qwen3-Embedding-8B"``, api ``=`` ``"router"`\
`)`\
`vectors``[`[`c`](https://rdrr.io/r/base/c.html)`(``"text"``, ``"n_dims"``)``]`

## Chat with Open-Source LLMs

\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(``"What is the tidyverse?"``, max_tokens ``=`` ``60``)`\
\
`# With a system prompt`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Explain logistic regression in two sentences."``,`\
`  system ``=`` ``"You are a statistics instructor. Use plain language."``,`\
`  max_tokens ``=`` ``80`\
`)`\
\
`# Multi-turn conversation`\
`convo`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(``system ``=`` ``"You are a helpful R tutor."``)`\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``convo``, ``"How do I read a CSV file?"``, max_tokens ``=`` ``60``, temperature ``=`` ``0``)`\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(`\
`  ``convo``,`\
`  ``"What about Excel files? Reply in one short sentence."``,`\
`  max_tokens ``=`` ``40``,`\
`  temperature ``=`` ``0`\
`)`\
`convo``$``history``[[`[`length`](https://rdrr.io/r/base/length.html)`(``convo``$``history``)``]``]``$``content`

## Text Generation

\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(``"Once upon a time in a land far away,"``, max_new_tokens ``=`` ``40``)`\
\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"The capital of France is [MASK]."``)`

## Structured Extraction and Tools

\
`# Turn unstructured text into typed columns`\
[`hf_extract`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)`(`\
`  ``"Amelie is a chef in Paris who mentions burnout."``,`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``name ``=`` ``"string"``, occupation ``=`` ``"string"``, city ``=`` ``"string"``, theme ``=`` ``"string"``)`\
`)`\
\
`# Tool calling with a tool-capable model`\
`add_tool`` ``<-`` `[`hf_tool`](https://farach.github.io/huggingfaceR/reference/hf_tool.md)`(``"add"``, ``"Add two numbers."``, `[`c`](https://rdrr.io/r/base/c.html)`(``x ``=`` ``"number"``, y ``=`` ``"number"``)``)`\
\
`convo`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(``model ``=`` ``"Qwen/Qwen2.5-72B-Instruct"``)`\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(`\
`  ``convo``,`\
`  ``"Use the add tool to add x=2 and y=3, then tell me the answer."``,`\
`  tools ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``add_tool``)``,`\
`  tool_choice ``=`` ``"auto"`\
`)`\
`convo`` ``<-`` `[`hf_run_tools`](https://farach.github.io/huggingfaceR/reference/hf_run_tools.md)`(``convo``, `[`list`](https://rdrr.io/r/base/list.html)`(``add ``=`` ``function``(``x``, ``y``)`` ``x`` ``+`` ``y``)``)`\
`convo``$``history``[[`[`length`](https://rdrr.io/r/base/length.html)`(``convo``$``history``)``]``]``$``content`

## Multimodal

Use the router for word timestamps. The default transcription model is
`openai/whisper-large-v3-turbo`. Inspect the first three words in
`chunks[[1]]` to see their start and end times in seconds.

\
`# Audio transcription`\
`audio`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
`transcript`` ``<-`` `[`hf_transcribe`](https://farach.github.io/huggingfaceR/reference/hf_transcribe.md)`(``audio``, return_timestamps ``=`` ``"word"``, api ``=`` ``"router"``)`\
[`substr`](https://rdrr.io/r/base/substr.html)`(``transcript``$``text``, ``1``, ``120``)`\
[`head`](https://rdrr.io/r/utils/head.html)`(``transcript``$``chunks``[[``1``]``]``, ``3``)`\
\
`# Image generation writes a file and returns raw bytes`\
`img`` ``<-`` `[`hf_text_to_image`](https://farach.github.io/huggingfaceR/reference/hf_text_to_image.md)`(`\
`  ``"a small red cube on a white background"``,`\
`  output ``=`` ``"man/figures/README-red-cube.jpg"``,`\
`  seed ``=`` ``1``,`\
`  num_inference_steps ``=`` ``2``,`\
`  guidance_scale ``=`` ``0``,`\
`  overwrite ``=`` ``TRUE`\
`)`\
`tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  content_type ``=`` ``img``$``content_type``,`\
`  bytes ``=`` `[`length`](https://rdrr.io/r/base/length.html)`(``img``$``image``[[``1``]``]``)``,`\
`  file_exists ``=`` `[`file.exists`](https://rdrr.io/r/base/files.html)`(``img``$``path``)`\
`)`\
`knitr``::`[`include_graphics`](https://rdrr.io/pkg/knitr/man/include_graphics.html)`(``"man/figures/README-red-cube.jpg"``)`\
\
`# Image understanding`\
`image`` ``<-`` ``"https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"`\
[`hf_classify_image`](https://farach.github.io/huggingfaceR/reference/hf_classify_image.md)`(``image``, top_k ``=`` ``3``)`\
[`hf_detect_objects`](https://farach.github.io/huggingfaceR/reference/hf_detect_objects.md)`(``image``, threshold ``=`` ``0.5``)`` ``|>`\
`  ``dplyr``::`[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``label`` ``==`` ``"cat"``)`

## Dedicated Inference Endpoints

Use a dedicated endpoint when a shared provider lacks a model or option
you need. **Hugging Face bills for the time the replica initializes and
runs, even between calls.** Check the [current
rates](https://huggingface.co/docs/inference-endpoints/pricing) before
you deploy.

| Example | Model | Tested US instance | USD/hour | USD for 15 minutes |
|----|----|----|---:|---:|
| Audio classification | `superb/wav2vec2-base-superb-ks` | Intel Sapphire Rapids x4 | 0.134 | 0.0335 |
| 256-dimensional embeddings | `Qwen/Qwen3-Embedding-8B` | NVIDIA L4 x1 | 0.80 | 0.20 |

Check rates with
[`hf_endpoint_hardware()`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)
and existing deployments with
[`hf_list_endpoints()`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md).
Changes require `confirm = TRUE`. The following **billable** example
creates a private CPU endpoint, waits for it, classifies a clip and
deletes the endpoint on return or error. The price check limits the
quoted hourly rate at creation. Total cost still depends on runtime.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`clip`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
`name`` ``<-`` `[`basename`](https://rdrr.io/r/base/basename.html)`(`[`tempfile`](https://rdrr.io/r/base/tempfile.html)`(``"hfr-audio-"``)``)`\
`sounds`` ``<-`` `[`hf_with_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(`\
`  ``name``, model ``=`` ``"superb/wav2vec2-base-superb-ks"``, task ``=`` ``"audio-classification"``,`\
`  instance_type ``=`` ``"intel-spr"``, instance_size ``=`` ``"x4"``, region ``=`` ``"us"``,`\
`  max_hourly_usd ``=`` ``0.14``, confirm ``=`` ``TRUE``,`\
`  fn ``=`` ``function``(``ep``)`` ``{`\
`    `[`hf_classify_audio`](https://farach.github.io/huggingfaceR/reference/hf_classify_audio.md)`(``clip``, model ``=`` ``ep``$``model``, top_k ``=`` ``2L``, endpoint_url ``=`` ``ep``$``url``)`\
`  ``}`\
`)`\
`sounds``[`[`c`](https://rdrr.io/r/base/c.html)`(``"label"``, ``"score"``)``]`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!``name`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)``$``name``)`

For a deployment you want to keep, use
[`hf_create_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_create_endpoint.md)
and
[`hf_wait_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md).
Pause it with
[`hf_pause_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md)
or permanently remove it with
[`hf_delete_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md).
After a crash or connection loss, check the
[dashboard](https://ui.endpoints.huggingface.co/) for running replicas.
The [dedicated endpoint
guide](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html)
covers GPU embeddings, scaling, resuming and verifying shutdown.

## Tidyverse Integration

Pass a column of reviews to
[`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)
and unpack its labels and scores.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`tidyr`](https://tidyr.tidyverse.org)`)`\
\
`reviews`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  id ``=`` ``1``:``3``,`\
`  text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    ``"This product is amazing!"``,`\
`    ``"Terrible experience."``,`\
`    ``"It's okay, nothing special."`\
`  ``)`\
`)`\
\
`reviews`` ``|>`\
`  `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(``sentiment ``=`` `[`hf_classify`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)`(``text``)``)`` ``|>`\
`  `[`unnest`](https://tidyr.tidyverse.org/reference/unnest.html)`(``sentiment``, names_sep ``=`` ``"_"``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``id``, ``text``, ``sentiment_label``, ``sentiment_score``)`

### Tidymodels

Use
[`step_hf_embed()`](https://farach.github.io/huggingfaceR/reference/step_hf_embed.md)
to turn a text column into numeric predictors. Baking the recipe calls
the embedding model.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`recipes`](https://github.com/tidymodels/recipes)`)`\
`train_data`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`  text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"Good value"``, ``"It broke"``, ``"Fast delivery"``, ``"Arrived late"``)``,`\
`  sentiment ``=`` `[`factor`](https://rdrr.io/r/base/factor.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``"positive"``, ``"negative"``, ``"positive"``, ``"negative"``)``)`\
`)`\
`rec`` ``<-`` `[`recipe`](https://recipes.tidymodels.org/reference/recipe.html)`(``sentiment`` ``~`` ``text``, data ``=`` ``train_data``)`` ``|>`\
`  `[`step_hf_embed`](https://farach.github.io/huggingfaceR/reference/step_hf_embed.md)`(``text``)`` ``|>`\
`  `[`prep`](https://recipes.tidymodels.org/reference/prep.html)`(``)`\
[`dim`](https://rdrr.io/r/base/dim.html)`(`[`bake`](https://recipes.tidymodels.org/reference/bake.html)`(``rec``, new_data ``=`` ``NULL``)``)`

### Semantic search

Embed the documents once and reuse the vectors for each query.

\
`docs`` ``<-`` `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(``text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"Fitting a regression"``, ``"Baking bread"``, ``"Training a classifier"``)``)`\
`index`` ``<-`` `[`hf_embed_text`](https://farach.github.io/huggingfaceR/reference/hf_embed_text.md)`(``docs``, ``text``)`\
[`hf_nearest_neighbors`](https://farach.github.io/huggingfaceR/reference/hf_nearest_neighbors.md)`(``index``, ``"machine learning"``, k ``=`` ``2``)`

## Search and download Hub files

Request only the fields you plan to compare. With `expand`, the result
uses the Hub’s field names, including `id` for the repository.

\
`models`` ``<-`` `[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(`\
`  task ``=`` ``"text-generation"``, gated ``=`` ``FALSE``, num_parameters ``=`` ``"min:1B,max:8B"``,`\
`  sort ``=`` ``"trending_score"``, expand ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"downloads"``, ``"trendingScore"``)``, limit ``=`` ``3`\
`)`\
`models``[`[`c`](https://rdrr.io/r/base/c.html)`(``"id"``, ``"downloads"``, ``"trendingScore"``)``]`

\
`repo`` ``<-`` ``"BAAI/bge-small-en-v1.5"`\
`files`` ``<-`` `[`hf_list_repo_files`](https://farach.github.io/huggingfaceR/reference/hf_list_repo_files.md)`(``repo``, recursive ``=`` ``FALSE``, limit ``=`` ``5``)`\
`files``[`[`c`](https://rdrr.io/r/base/c.html)`(``"path"``, ``"size"``)``]`\
`readme`` ``<-`` `[`hf_hub_download`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md)`(``repo``, ``"README.md"``)`\
[`readLines`](https://rdrr.io/r/base/readLines.html)`(``readme``, n ``=`` ``3``)`

## Guides for 2.5.3

The [local model
guide](https://farach.github.io/huggingfaceR/articles/local-models.html)
shows how to load a task-specific Transformers model. Existing calls to
[`hf_load_AutoModel_for_task()`](https://farach.github.io/huggingfaceR/reference/hf_load_AutoModel_for_task.md)
can keep the R argument `use_auth_token`.

- [Getting
  started](https://farach.github.io/huggingfaceR/articles/getting-started.html)
  covers setup and a first request.
- [Classification](https://farach.github.io/huggingfaceR/articles/text-classification.html)
  compares sentiment, zero-shot labels and decision scores.
- [Embeddings](https://farach.github.io/huggingfaceR/articles/embeddings-and-similarity.html)
  covers vector formats, search and clustering.
- [Dedicated Inference
  Endpoints](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html)
  walks through deployment, costs, calls from R and shutdown.
- [Structured extraction and
  tools](https://farach.github.io/huggingfaceR/articles/structured-extraction-and-tools.html)
  shows how to run R functions from a conversation.
- [Images, audio and
  video](https://farach.github.io/huggingfaceR/articles/multimodal-images-audio-speech.html)
  covers speech, segmentation, image edits and video generation.
- [Hub
  files](https://farach.github.io/huggingfaceR/articles/hub-download-upload-share.html)
  covers provider metadata, downloads and guarded uploads.
- [Anthropic Economic
  Index](https://farach.github.io/huggingfaceR/articles/anthropic-economic-index.html)
  applies these tools to a research dataset.
- [GDPval](https://farach.github.io/huggingfaceR/articles/openai-gdpval-benchmark.html)
  checks how many tasks list supporting files.

## License

MIT
