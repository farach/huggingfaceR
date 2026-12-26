# Dedicated Inference Endpoints

Use a dedicated endpoint when a shared provider does not serve your
model or support the options you need. Hugging Face runs a copy of the
model on hardware you choose. You manage the deployment in the dashboard
and send requests from R with `endpoint_url`.

Choose **one** of the examples below. Have the R code ready before you
deploy, and [shut down the endpoint](#shutdown) as soon as you finish,
even if a request fails.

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

``` r

hourly_usd <- c(audio = 0.134, embeddings = 0.80)
minutes <- 15
replicas <- 1
cost_usd <- hourly_usd * minutes / 60 * replicas
cost_usd
```

    ##      audio embeddings 
    ##     0.0335     0.2000

``` r

sum(cost_usd)
```

    ## [1] 0.2335

## Prepare R and the dashboard

1.  Check the [billing account](https://huggingface.co/settings/billing)
    that will own the endpoint. Make sure it can pay for the selected
    hardware.
2.  Create a [fine-grained
    token](https://huggingface.co/settings/tokens) with permission to
    **make calls to Inference Endpoints**. Set `HF_TOKEN` in your R
    environment. Keep tokens out of scripts and notebooks. The dashboard
    handles deployment, so the R examples need no permission to manage
    endpoints.
3.  Open the [Inference Endpoints
    dashboard](https://ui.endpoints.huggingface.co/) and start a [new
    endpoint](https://huggingface.co/docs/inference-endpoints/guides/create_endpoint).
    Confirm the account or organization, give the test a unique name and
    choose one of the model configurations below.
4.  In
    [configuration](https://huggingface.co/docs/inference-endpoints/guides/configuration),
    restrict access to yourself or your organization. **Authenticated**
    can allow other Hugging Face users to call the endpoint. Check the
    access description before sharing the URL.
5.  Set the minimum replicas to **0**, the maximum to **1** and the
    [idle
    timeout](https://huggingface.co/docs/inference-endpoints/guides/autoscaling)
    to **15 minutes**. This limits idle time. Continuous requests can
    keep the endpoint running indefinitely.

Run this setup in an interactive R session. The helper accepts the
Hugging Face endpoint base URL copied from your dashboard. The package
sends your token and inputs there, so only paste a URL you trust.

``` r

library(huggingfaceR)

read_endpoint <- function() {
  url <- trimws(readline("Paste the endpoint URL: "))
  if (!grepl("^https://[a-z0-9.-]+[.]endpoints[.]huggingface[.]cloud/?$", url)) {
    stop("Copy the HTTPS base URL from your Hugging Face endpoint.")
  }
  sub("/$", "", url)
}
```

## Classify audio on a CPU

Choose the [SUPERB keyword
model](https://huggingface.co/superb/wav2vec2-base-superb-ks) and the
following settings. The model ranks short spoken commands.

| Setting  | Value                                         |
|----------|-----------------------------------------------|
| Model ID | `superb/wav2vec2-base-superb-ks`              |
| Task     | Audio classification (`audio-classification`) |
| Server   | Hugging Face Transformers, PyTorch            |
| Hardware | US, CPU, `intel-spr`, `x4`                    |

Check the hourly estimate, select **Create Endpoint** and wait for
**Running**. Copy the endpoint URL. Run the next block and paste the URL
at the prompt.

``` r

Sys.setenv(HF_AUDIO_ENDPOINT = read_endpoint())
clip <- "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"
sounds <- hf_classify_audio(
  clip, model = "superb/wav2vec2-base-superb-ks", top_k = 2L,
  endpoint_url = Sys.getenv("HF_AUDIO_ENDPOINT")
)
sounds[c("label", "score")]
stopifnot(nrow(sounds) == 2L, all(is.finite(sounds$score)))
```

The test returned `up` (0.487) and `_unknown_` (0.196). These are
keyword scores. To recover the words spoken, see the [transcription
examples](https://farach.github.io/huggingfaceR/dev/articles/multimodal-images-audio-speech.md).
[Shut down the CPU](#shutdown) before starting another deployment.

## Request 256-dimensional embeddings on a GPU

Choose [Qwen3
Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-8B). Use a server
that accepts both `dimensions` and `encoding_format` at
`/v1/embeddings`. The following configuration passed the live test.

| Setting | Value |
|----|----|
| Model ID | `Qwen/Qwen3-Embedding-8B` |
| Task | Feature extraction (`feature-extraction`) |
| Server | [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference) (TEI) |
| Hardware | US, GPU, `nvidia-l4`, `x1` |

For the L4 test we used the TEI image
`ghcr.io/huggingface/text-embeddings-inference:89-1.10`, port `80` and
health route `/health`. In the advanced settings, the container
environment variables were `DTYPE=float16`, `MAX_BATCH_TOKENS=2048`,
`MAX_CLIENT_BATCH_SIZE=4` and `AUTO_TRUNCATE=true`.

Check the hourly estimate, select **Create Endpoint** and wait for
**Running**. Copy the base URL. With `api = "router"`,
[`hf_embed()`](https://farach.github.io/huggingfaceR/dev/reference/hf_embed.md)
appends `/v1/embeddings` for you.

``` r

Sys.setenv(HF_EMBEDDING_ENDPOINT = read_endpoint())
compact <- hf_embed(
  c("bank transfer", "wire payment"), model = "Qwen/Qwen3-Embedding-8B",
  api = "router", dimensions = 256L, encoding_format = "base64",
  endpoint_url = Sys.getenv("HF_EMBEDDING_ENDPOINT")
)
compact[c("text", "n_dims")]
stopifnot(identical(lengths(compact$embedding), c(256L, 256L)))
```

Each row should contain a numeric vector of length 256. The package
decodes the Base64 values. You can [compare the
vectors](https://farach.github.io/huggingfaceR/dev/articles/embeddings-and-similarity.md)
locally after you shut down the GPU.

## Shut down and verify

1.  Return to the [dashboard](https://ui.endpoints.huggingface.co/) and
    check the owner and endpoint name. **Pause** to keep the
    configuration for later. For a disposable test, choose **Delete**
    and confirm. Deletion permanently removes the deployment and its
    logs.
2.  Refresh the list. Check that each test endpoint shows **Paused** or
    has disappeared. A [scaled-to-zero
    endpoint](https://huggingface.co/docs/huggingface_hub/guides/inference_endpoints)
    can restart and incur charges when it receives a request. A paused
    endpoint requires an explicit resume.
3.  Clear the local URLs you set. Closing R or removing an environment
    variable leaves the remote deployment unchanged.

``` r

Sys.unsetenv(c("HF_AUDIO_ENDPOINT", "HF_EMBEDDING_ENDPOINT"))
```

Check usage in the owning account’s billing settings. If your token can
read billing data, `hf_get_credits()$balanceUsd` shows the personal
credit balance. Other activity can affect that balance, and charges may
appear with a delay.
