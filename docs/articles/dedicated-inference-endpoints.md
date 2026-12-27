# Dedicated Inference Endpoints

Use a dedicated endpoint when shared providers lack a model or option.
With
[`hf_with_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md),
R starts a private deployment, waits for it, runs your function and
deletes the deployment. For a longer project, [manage the endpoint
yourself](#manage) and pause it between sessions.

All deployment examples below **spend money**. Run one at a time. The
price calculator and hardware lookup do not start replicas.

## Estimate the cost

Hugging Face quotes an hourly rate and bills by the minute for each
replica. For a successful deployment, count initialization and running
time, including time spent waiting between calls. Check the [current
prices](https://huggingface.co/docs/inference-endpoints/pricing) and the
quote for your region before you deploy.

| Example | US hardware tested in December 2026 | USD/hour | USD for 15 minutes |
|----|----|---:|---:|
| [Audio classification](#audio) | Intel Sapphire Rapids x4, 4 vCPUs, 8 GB RAM | 0.134 | 0.0335 |
| [Shorter embeddings](#embeddings) | NVIDIA L4 x1, 24 GB GPU memory | 0.80 | 0.20 |

In one live test we deleted each endpoint within a minute of requesting
it. The two charges totaled about **USD 0.0156**. Startup time varies.
Keeping both running for 15 billable minutes each would cost **USD
0.2335**.

Change the rates, minutes and replica count to estimate your own cost.
For a changing replica count, calculate each interval separately and add
the results.

\
`hourly_usd`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(``audio ``=`` ``0.134``, embeddings ``=`` ``0.80``)`\
`minutes`` ``<-`` ``15`\
`replicas`` ``<-`` ``1`\
`cost_usd`` ``<-`` ``hourly_usd`` ``*`` ``minutes`` ``/`` ``60`` ``*`` ``replicas`\
`cost_usd`

    ##      audio embeddings
    ##     0.0335     0.2000

\
[`sum`](https://rdrr.io/r/base/sum.html)`(``cost_usd``)`

    ## [1] 0.2335

## Set up access

Check [billing](https://huggingface.co/settings/billing) for the account
that will own the endpoint. Create a [fine-grained
token](https://huggingface.co/docs/hub/security-tokens) with permission
to **manage Inference Endpoints** and **make calls to Inference
Endpoints**. Set `HF_TOKEN` in your R environment or use
[`hf_set_token()`](https://farach.github.io/huggingfaceR/reference/hf_set_token.md)
interactively. Keep credentials out of server environment variables,
scripts and notebooks.

The default owner is the authenticated user. Pass `namespace = "my-org"`
to every management call for an organization. The endpoint owner pays
for compute. The separate `HF_BILL_TO` setting does not select the
owner.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`hardware`` ``<-`` `[`hf_endpoint_hardware`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)`\
[`subset`](https://rdrr.io/r/base/subset.html)`(``hardware``, ``region`` ``==`` ``"us"`` ``&`` ``instance_type`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`c`](https://rdrr.io/r/base/c.html)`(``"intel-spr"``, ``"nvidia-l4"``)``,`\
`       select ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``instance_type``, ``instance_size``, ``hourly_usd``, ``availability``)``)`\
[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)`

Changes require `confirm = TRUE`. Creation checks the hardware catalog
and defaults to private access, zero to one replica and a 15-minute
[idle
timeout](https://huggingface.co/docs/inference-endpoints/guides/autoscaling).
Choose the [access
level](https://huggingface.co/docs/inference-endpoints/guides/configuration)
carefully. Even `type = "authenticated"` can allow other Hugging Face
users to make requests.

At creation, `max_hourly_usd` checks the quoted price multiplied by
`max_replica`. This guard applies once. A later update can change the
cost, and even a single replica can run indefinitely. The `timeout`
argument limits the wait for startup in seconds. It does not limit your
callback’s runtime or total charges.

## Classify audio on a CPU

This example deploys the [SUPERB keyword
model](https://huggingface.co/superb/wav2vec2-base-superb-ks) on four
CPU cores. `fn` receives a one-row tibble with the running endpoint’s
model ID and HTTPS URL. The return value stays in R after the endpoint
is gone.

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
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!``name`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)``$``name``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``sounds``)`` ``==`` ``2L``, `[`all`](https://rdrr.io/r/base/all.html)`(`[`is.finite`](https://rdrr.io/r/base/is.finite.html)`(``sounds``$``score``)``)``)`

A live request returned `up` and `_unknown_`. This model scores
keywords. To recover the words spoken, see the [transcription
examples](https://farach.github.io/huggingfaceR/articles/multimodal-images-audio-speech.md).

## Request 256-dimensional embeddings on a GPU

Use [Text Embeddings
Inference](https://github.com/huggingface/text-embeddings-inference)
with [Qwen3 Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-8B).
The server image below targets an NVIDIA L4. Check compatibility before
changing hardware. The package appends `/v1/embeddings` to the base URL
and decodes the Base64 response.

\
`name`` ``<-`` `[`basename`](https://rdrr.io/r/base/basename.html)`(`[`tempfile`](https://rdrr.io/r/base/tempfile.html)`(``"hfr-embed-"``)``)`\
`compact`` ``<-`` `[`hf_with_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(`\
`  ``name``, model ``=`` ``"Qwen/Qwen3-Embedding-8B"``, task ``=`` ``"feature-extraction"``,`\
`  instance_type ``=`` ``"nvidia-l4"``, instance_size ``=`` ``"x1"``, region ``=`` ``"us"``,`\
`  image ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``tei ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(`\
`    url ``=`` ``"ghcr.io/huggingface/text-embeddings-inference:89-1.10"``,`\
`    port ``=`` ``80L``, healthRoute ``=`` ``"/health"`\
`  ``)``)``,`\
`  env ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``DTYPE ``=`` ``"float16"``, MAX_BATCH_TOKENS ``=`` ``"2048"``,`\
`             MAX_CLIENT_BATCH_SIZE ``=`` ``"4"``, AUTO_TRUNCATE ``=`` ``"true"``)``,`\
`  max_hourly_usd ``=`` ``0.80``, confirm ``=`` ``TRUE``,`\
`  fn ``=`` ``function``(``ep``)`` ``{`\
`    `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(`\
`      `[`c`](https://rdrr.io/r/base/c.html)`(``"bank transfer"``, ``"wire payment"``)``, model ``=`` ``ep``$``model``,`\
`      api ``=`` ``"router"``, dimensions ``=`` ``256L``, encoding_format ``=`` ``"base64"``,`\
`      endpoint_url ``=`` ``ep``$``url`\
`    ``)`\
`  ``}`\
`)`\
`compact``[`[`c`](https://rdrr.io/r/base/c.html)`(``"text"``, ``"n_dims"``)``]`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`identical`](https://rdrr.io/r/base/identical.html)`(`[`lengths`](https://rdrr.io/r/base/lengths.html)`(``compact``$``embedding``)``, `[`c`](https://rdrr.io/r/base/c.html)`(``256L``, ``256L``)``)``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!``name`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``)``$``name``)`

You can [compare the
vectors](https://farach.github.io/huggingfaceR/articles/embeddings-and-similarity.md)
locally after the GPU stops. For either temporary example, cleanup also
runs on an ordinary R error or interrupt. An abrupt process exit or
network failure can leave a deployment running. [Verify
shutdown](#shutdown) before leaving the session.

## Manage a reusable endpoint

Use a unique name and keep the returned owner and name together.
[`hf_create_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_create_endpoint.md)
returns as soon as Hugging Face accepts the request. The other
management actions can also return before the transition ends. Check
readiness with
[`hf_wait_endpoint()`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)
before calling the model.

\
`created`` ``<-`` `[`hf_create_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_create_endpoint.md)`(`\
`  name ``=`` `[`basename`](https://rdrr.io/r/base/basename.html)`(`[`tempfile`](https://rdrr.io/r/base/tempfile.html)`(``"hfr-keep-"``)``)``,`\
`  model ``=`` ``"superb/wav2vec2-base-superb-ks"``, task ``=`` ``"audio-classification"``,`\
`  instance_type ``=`` ``"intel-spr"``, instance_size ``=`` ``"x4"``,`\
`  max_hourly_usd ``=`` ``0.14``, confirm ``=`` ``TRUE`\
`)`\
`id`` ``<-`` ``created``$``name`\
`owner`` ``<-`` ``created``$``namespace`\
`ready`` ``<-`` `[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, namespace ``=`` ``owner``, timeout ``=`` ``300``)`\
`clip`` ``<-`` ``"https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"`\
[`hf_classify_audio`](https://farach.github.io/huggingfaceR/reference/hf_classify_audio.md)`(``clip``, model ``=`` ``ready``$``model``, top_k ``=`` ``2L``, endpoint_url ``=`` ``ready``$``url``)`

Inspect or change scaling without redeploying from scratch. This update
changes only the idle timeout. Use `min_replica` and `max_replica` to
adjust capacity. Check the hourly rate before raising either bound.

\
[`hf_get_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``id``, namespace ``=`` ``owner``)`\
[`hf_update_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_create_endpoint.md)`(``id``, namespace ``=`` ``owner``, scale_to_zero_timeout ``=`` ``20L``,`\
`                   confirm ``=`` ``TRUE``)`\
[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, namespace ``=`` ``owner``)`

## Shut down and verify

**Pause** to stop compute and retain the configuration. Wait for
`paused` before leaving. Closing R leaves a manually created endpoint
unchanged.

\
[`hf_pause_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md)`(``id``, namespace ``=`` ``owner``, confirm ``=`` ``TRUE``)`\
[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, state ``=`` ``"paused"``, namespace ``=`` ``owner``)`

**Resume** only when ready to pay for compute again. If you prefer
automatic wake-up, scale a running endpoint to zero. A new inference
request can restart it and incur charges. Scaling to zero requires a
zero minimum and an idle timeout.

\
[`hf_resume_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md)`(``id``, namespace ``=`` ``owner``, confirm ``=`` ``TRUE``)`\
`ready`` ``<-`` `[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, namespace ``=`` ``owner``)`\
[`hf_scale_endpoint_to_zero`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md)`(``id``, namespace ``=`` ``owner``, confirm ``=`` ``TRUE``)`\
[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, state ``=`` ``"scaledToZero"``, namespace ``=`` ``owner``)`

**Delete** to permanently remove the endpoint, including its
configuration and logs. You can delete a paused endpoint directly. Check
the owner and name before proceeding.

\
[`hf_delete_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_pause_endpoint.md)`(``id``, namespace ``=`` ``owner``, confirm ``=`` ``TRUE``)`\
[`hf_wait_endpoint`](https://farach.github.io/huggingfaceR/reference/hf_wait_endpoint.md)`(``id``, state ``=`` ``"deleted"``, namespace ``=`` ``owner``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!``id`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`hf_list_endpoints`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)`(``namespace ``=`` ``owner``)``$``name``)`

After a timeout, crash or cleanup warning, inspect
[`hf_list_endpoints()`](https://farach.github.io/huggingfaceR/reference/hf_list_endpoints.md)
or the [dashboard](https://ui.endpoints.huggingface.co/) in the correct
account. Pause or delete any test deployment that remains. A wait
timeout alone does not stop a reusable deployment.

If your token has billing access, compare `hf_get_credits()$balanceUsd`
before and after the test. For an organization use
`hf_get_credits(organization = owner)`. Other activity and delayed
charges can affect the difference.
