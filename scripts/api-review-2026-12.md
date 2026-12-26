# Hugging Face API review, 25 December 2026

This review covers changes relevant to huggingfaceR since its last source
update on 1 November 2026, plus gaps between that version and the current
HTTP APIs. The starting revision was `913e0e6`. These changes are included
in huggingfaceR 2.5.0.

## What changed for R users

| Area | Finding and package change |
|---|---|
| Chat routing | On 17 November Hugging Face [announced OpenRouter routing](https://huggingface.co/changelog). The [default policy](https://huggingface.co/docs/inference-providers/routing) considers price, speed and reliability. Chat accepts `:fastest`, `:cheapest` and explicit provider suffixes. Pinning a provider prevents failover. Hugging Face tokens still work. |
| Model selection | [Router metadata](https://huggingface.co/docs/inference-providers/hub-api) now includes provider uptime, supported fields, maximum output length, throughput, cache pricing and reasoning settings. `hf_router_models()` retrieves the catalog once. `hf_check_inference()` asks the Hub for status and mappings together. Dedicated deployment compatibility alone cannot establish current provider availability. |
| Conversations | [Prompt caching](https://huggingface.co/docs/inference-providers/prompt-caching) benefits from an unchanged prefix and a stable session UUID. `hf_conversation(session_id = ...)` keeps that header across turns and tool calls. `hf_chat(details = TRUE)` exposes usage and finish reason. The [chat reference](https://huggingface.co/docs/inference-providers/tasks/chat-completion) describes streaming usage and tool choices. |
| Native generation APIs | [Responses](https://huggingface.co/docs/inference-providers/guides/responses-api) is in beta. [Messages](https://huggingface.co/docs/inference-providers/guides/messages-api) has its own content blocks and requires an output budget. The R wrappers return native objects or decoded events, and accept named model options. [Reasoning controls](https://huggingface.co/docs/inference-providers/guides/reasoning-controls) differ by API. |
| Decisions | [System One](https://huggingface.co/docs/inference-providers/guides/decision-models) scores multiple questions in one request. Use `hf_decide()` for a probability, category distribution or ordered rating. |
| Embeddings | Hugging Face marks its old feature-extraction guide deprecated and recommends [the embeddings API](https://huggingface.co/docs/inference-providers/guides/embeddings). Choose `api = "router"` to bypass provider discovery. Auto mode keeps the existing task route for hf-inference and dedicated endpoints. It can use other providers without changing the return type. Dimensions and base64 depend on the provider. |
| Audio | [Speech synthesis](https://huggingface.co/docs/inference-providers/guides/text-to-speech) and [transcription](https://huggingface.co/docs/inference-providers/guides/speech-to-text) have versioned endpoints. Use `language` for transcription when known. The [audio classification reference](https://huggingface.co/docs/inference-providers/tasks/audio-classification) lists no public provider, so its example uses a dedicated task endpoint. |
| Images and video | [Segmentation](https://huggingface.co/docs/inference-providers/tasks/image-segmentation) returns decoded masks. Image generation, edits and video support the [Fal AI request and queue formats](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/inference/_providers/fal_ai.py). A job can continue after polling stops. Check its status before resubmitting. |
| Billing | The [Hub client releases](https://github.com/huggingface/huggingface_hub/releases) added account credit inspection. `hf_get_credits()` is read-only. Identify an organization explicitly even when HF_BILL_TO is set. |
| Discovery | [Hub search](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api) has repeated filters, metadata selection, parameter ranges and trending sort. Paper queries now use the ranked search endpoint. Tree listings follow subsequent pages and encode branch names separately from paths. |
| Dataset viewer | The [viewer guide](https://huggingface.co/docs/dataset-viewer/index) covers split names, sizes, Parquet manifests, statistics and Croissant metadata. Inspect those before loading data. Column selection reduces conversion work. The client still downloads each selected shard in full. |
| Uploads | The [Hub specification](https://huggingface.co/.well-known/openapi.json) and [official upload client](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/_commit_api.py) describe preupload and commit requests. The client checks the target path without enumerating the tree. It handles regular and basic Git LFS uploads. Multipart LFS and Xet-only transfers require another client. All write helpers retain explicit confirmation. |

## Performance measurements

The following Windows R 4.6.1 measurements are medians of nine warmed runs.
The benchmark compared outputs with `identical()` before timing. Wall times
depend on machine load. No provider response times or network traffic are
included.

| R-side work | Starting version | Updated version |
|---|---:|---:|
| Assemble 1,000 chat bodies | 227.5 ms | 4.3 ms |
| Prepare 1,000 task requests and extract their payloads | 559.4 ms | 15.5 ms |
| Combine 10,000 Hub records | 54.4 ms | 47.6 ms |

Run these commands against two separate installed libraries, using a new
reference file for each comparison.

```sh
Rscript scripts/profile-router.R path/to/baseline-library reference.rds
Rscript scripts/profile-router.R path/to/updated-library reference.rds
```

For hosted work, batch embeddings, request only the fields needed, and
choose providers based on throughput or first-token latency as appropriate.
Use bounded concurrency for independent requests. Each successful generation
can incur a separate charge. The optional RcppSimdJson parser helps with
large numeric responses. In a separate five-run comparison using 100
router embeddings of 384 dimensions, decoding took 380 ms with jsonlite and
8.3 ms with RcppSimdJson. Both restored the original ordering and matched
to within 1e-12. These measurements were taken under load, so rerun locally
to estimate the benefit on a particular machine.

## Validation and boundaries

Public reads covered the full router catalog, individual models and providers,
Hub searches, repository files, dataset metadata and projected rows.
Authenticated reads checked the account and credit response shapes.
Live examples exercised streaming, embeddings, speech synthesis and
transcription, segmentation, image generation and editing, and video.
The live classification response contained a ranked list per input.
Regression tests now cover that format alongside the older single wrapper.
Live tests also verified two ranked audio labels and two decoded
256-dimensional vectors on temporary dedicated endpoints. Both deployments
were deleted and their absence verified. Repository writes used fixtures.

Run `Rscript --vanilla scripts/test-examples.R public` from the repository
root after installing the package. The runner reads the labeled examples
directly from the README and articles. It checks the installed version and
fails on unexpected results. The `account` group reads authenticated data
without printing account values. The `inference` and `media` groups make
billable requests, including video generation in `media`. The `endpoint`
group requires trusted deployments in `HF_EMBEDDING_ENDPOINT` and
`HF_AUDIO_ENDPOINT`. Run each group separately with an appropriate token.
Provider availability, pricing, schema support and model limits can change.

The [Hub changelog](https://huggingface.co/changelog) also covers OAuth
administration, OCI container repositories, the site feed and Lean file
rendering. Dedicated deployments use the
[Inference Endpoints management API](https://api.endpoints.huggingface.cloud/).
The examples that create hardware are disabled during builds and excluded
from the general example runner. Sandbox, bucket and job management remain
outside the package's inference, data and repository workflows.
