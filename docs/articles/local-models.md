# Local embeddings and text classification

## Choose where computation happens

[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)
and
[`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md)
still use hosted inference. Nothing in this workflow changes their
defaults or initializes Python when you load the package.

The explicit local functions run embeddings and text classification on
your computer. After the initial model download, they can work offline
without sending your input text to an inference provider. There are no
hosted inference charges, but you supply the disk space, memory, and
compute. Public models in this example do not require an API token.
Private or gated models may require a read token and acceptance of the
model’s terms.

This first local workflow supports standard Transformers classifiers and
Sentence Transformers embedding models with **safetensors** weights. It
does not run arbitrary repository Python code, support every Hub model,
or manage a local chat server. Embedding snapshots must include
`modules.json` with a root Transformer followed by built-in Pooling or
Normalize modules. A transformer-only cache is rejected rather than
silently changing the model’s pooling behavior. Adapter and
custom-module repositories are unsupported.

## Set up the optional Python stack

Install `reticulate` once if it is not already installed:

\
[`install.packages`](https://rdrr.io/r/utils/install.packages.html)`(``"reticulate"``)`

\
[`hf_local_setup`](https://farach.github.io/huggingfaceR/reference/hf_local_setup.md)`(``)`

Setup declares the Python requirements; the first local operation may
download a compatible Python interpreter and packages, including
PyTorch, Transformers, and Sentence Transformers. This can take several
minutes and substantial disk space. The default device is the CPU.

If you already select a Python environment with `reticulate`, that
choice is respected. It must contain compatible dependencies; installing
packages into a different environment will not fix the selected one. See
[reticulate’s environment
documentation](https://rstudio.github.io/reticulate/articles/python_packages.html).
API-only users do not need this setup.

Use matching R and Python architectures. In particular, x64 R emulation
on Windows ARM can crash when loading Python-related R packages;
successful-looking console output does not establish that the process
finished successfully. The automated real-model runs for this workflow
use native Linux CPU runners.

## When do I need a Python model object?

Use
[`hf_list_models()`](https://farach.github.io/huggingfaceR/reference/hf_list_models.md)
to check a repository ID or
[`hf_list_datasets()`](https://farach.github.io/huggingfaceR/reference/hf_list_datasets.md)
to look up dataset tags. Those lookups use the public Hub API directly
from R. They require network access and leave the Python session alone.

If you need the classification head or configuration, load a
Transformers model. The first call can download the weights. Use a
Python environment with Transformers and PyTorch installed, as described
above.

\
`model`` ``<-`` `[`hf_load_AutoModel_for_task`](https://farach.github.io/huggingfaceR/reference/hf_load_AutoModel_for_task.md)`(`\
`  model_type ``=`` ``"AutoModelForSequenceClassification"``,`\
`  model_id ``=`` ``"cardiffnlp/twitter-roberta-base-sentiment-latest"`\
`)`\
`model``$``config``$``num_labels`\
`model``$``config``$``id2label`

Inspect the label mapping before interpreting a class index. For a
prediction table, follow the
[`hf_classify_local()`](https://farach.github.io/huggingfaceR/reference/hf_classify_local.md)
workflow below.

For a private model, keep the R argument `use_auth_token`. The helper
passes it to Transformers as `token`. Read the value from the
environment and use an ID you have permission to access.

\
`id`` ``<-`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_PRIVATE_MODEL_ID"``)`\
`token`` ``<-`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_TOKEN"``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nzchar`](https://rdrr.io/r/base/nchar.html)`(``id``)``, `[`nzchar`](https://rdrr.io/r/base/nchar.html)`(``token``)``)`\
`private_model`` ``<-`` `[`hf_load_AutoModel_for_task`](https://farach.github.io/huggingfaceR/reference/hf_load_AutoModel_for_task.md)`(`\
`  model_type ``=`` ``"AutoModelForSequenceClassification"``,`\
`  model_id ``=`` ``id``, use_auth_token ``=`` ``token`\
`)`

## Download reproducible model snapshots

Pin a full commit revision rather than relying on a moving `main`
branch. The download helper uses Hugging Face’s version-aware cache and
preserves the repository’s subdirectories. It retrieves safetensors
weights and standard configuration/tokenizer files, not every
alternative model format.

\
`cache_dir`` ``<-`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(`\
`  ``"HF_LOCAL_CACHE_DIR"``,`\
`  unset ``=`` ``tools``::`[`R_user_dir`](https://rdrr.io/r/tools/userdir.html)`(``"huggingfaceR"``, ``"cache"``)`\
`)`\
\
`embedding_id`` ``<-`` ``"sentence-transformers/all-MiniLM-L6-v2"`\
`embedding_revision`` ``<-`` ``"1110a243fdf4706b3f48f1d95db1a4f5529b4d41"`\
`classifier_id`` ``<-`` ``"distilbert/distilbert-base-uncased-finetuned-sst-2-english"`\
`classifier_revision`` ``<-`` ``"714eb0fa89d2f80546fda750413ed43d93601a13"`\
\
`embedding_path`` ``<-`` `[`hf_download_model`](https://farach.github.io/huggingfaceR/reference/hf_download_model.md)`(`\
`  ``embedding_id``, revision ``=`` ``embedding_revision``, cache_dir ``=`` ``cache_dir`\
`)`\
`classifier_path`` ``<-`` `[`hf_download_model`](https://farach.github.io/huggingfaceR/reference/hf_download_model.md)`(`\
`  ``classifier_id``, revision ``=`` ``classifier_revision``, cache_dir ``=`` ``cache_dir`\
`)`\
\
[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`  task ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"embed"``, ``"classify"``)``,`\
`  snapshot ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`[`basename`](https://rdrr.io/r/base/basename.html)`(``embedding_path``)``, `[`basename`](https://rdrr.io/r/base/basename.html)`(``classifier_path``)``)`\
`)`

Downloading again reuses the cache. A snapshot is a directory containing
the model’s files, not a single weight file. For example, the embedding
model also needs its pooling configuration:

\
[`list.files`](https://rdrr.io/r/base/list.files.html)`(``embedding_path``, pattern ``=`` ``"config.json$"``, recursive ``=`` ``TRUE``)`

## Load once, embed many texts

Loading from a downloaded directory uses local files only. Tokenizer and
model components come from the same snapshot.

\
`embedding_model`` ``<-`` `[`hf_load_local_model`](https://farach.github.io/huggingfaceR/reference/hf_load_local_model.md)`(`\
`  ``embedding_path``, task ``=`` ``"embed"``, local_files_only ``=`` ``TRUE`\
`)`\
`embedding_model`

\
`sentences`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"The cat sat on the mat."``,`\
`  ``"A feline is resting on a rug."``,`\
`  ``"The database server needs an update."`\
`)`\
`embeddings`` ``<-`` `[`hf_embed_local`](https://farach.github.io/huggingfaceR/reference/hf_embed_local.md)`(`\
`  ``sentences``, ``embedding_model``, batch_size ``=`` ``2L``, normalize ``=`` ``TRUE`\
`)`\
`embeddings`\
\
`# A small view of the actual numeric output`\
[`round`](https://rdrr.io/r/base/Round.html)`(`[`do.call`](https://rdrr.io/r/base/do.call.html)`(``rbind``, ``embeddings``$``embedding``)``[``, ``1``:``8``]``, ``4``)`

The output has the same `text`, `embedding`, and `n_dims` columns as
[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md).
Each embedding is a numeric vector in a list-column.

\
`similarities`` ``<-`` `[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``embeddings``)`\
`similarities`\
\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`\
`  `[`all`](https://rdrr.io/r/base/all.html)`(``embeddings``$``n_dims`` ``==`` ``384L``)``,`\
`  ``similarities``$``similarity``[``1``]`` ``>`` ``similarities``$``similarity``[``2``]`\
`)`

These values describe this model’s representation of these sentences.
They are not a general accuracy benchmark. Other embedding models may
require query or document prefixes; follow the model card when using
them for retrieval.

## Classify text locally

\
`classifier`` ``<-`` `[`hf_load_local_model`](https://farach.github.io/huggingfaceR/reference/hf_load_local_model.md)`(`\
`  ``classifier_path``, task ``=`` ``"classify"``, local_files_only ``=`` ``TRUE`\
`)`\
`reviews`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"I loved this movie. The acting was wonderful!"``,`\
`  ``"I hated this movie. It was a complete waste of time."`\
`)`\
`classification`` ``<-`` `[`hf_classify_local`](https://farach.github.io/huggingfaceR/reference/hf_classify_local.md)`(``reviews``, ``classifier``, batch_size ``=`` ``2L``)`\
`classification`\
\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`\
`  `[`identical`](https://rdrr.io/r/base/identical.html)`(``classification``$``label``, `[`c`](https://rdrr.io/r/base/c.html)`(``"POSITIVE"``, ``"NEGATIVE"``)``)``,`\
`  `[`all`](https://rdrr.io/r/base/all.html)`(``classification``$``score`` ``>`` ``0.9``)`\
`)`

This English movie-review sentiment model returns one highest-scoring
label per text, with the same `text`, `label`, and `score` columns as
[`hf_classify()`](https://farach.github.io/huggingfaceR/reference/hf_classify.md).
Scores are model outputs, not a guarantee of calibrated confidence or
suitability for a new domain.

Long inputs are truncated to the classifier’s tokenizer limit by
default. Set `truncation = FALSE` to disable that behavior; an
over-length input can then fail rather than being silently shortened.
These helpers do not split long documents into meaning-preserving
chunks.

## Missing values, repeated text, and reuse

\
[`hf_classify_local`](https://farach.github.io/huggingfaceR/reference/hf_classify_local.md)`(`[`c`](https://rdrr.io/r/base/c.html)`(``reviews``[``1``]``, ``NA_character_``, ``reviews``[``1``]``)``, ``classifier``)`\
[`hf_embed_local`](https://farach.github.io/huggingfaceR/reference/hf_embed_local.md)`(`[`c`](https://rdrr.io/r/base/c.html)`(``sentences``[``1``]``, ``NA_character_``, ``sentences``[``1``]``)``, ``embedding_model``)`

Input order and duplicates are preserved. Missing text produces missing
output, and empty or entirely missing vectors do not invoke the
prediction backend. Classification also treats empty strings as missing
text. Embedding models accept empty strings and produce their
model-specific representation.

Keep a loaded model handle for repeated calls in the same R session. A
handle contains Python objects: **do not use
[`saveRDS()`](https://rdrr.io/r/base/readRDS.html) to move it between
sessions**. Save the model ID and revision, or the snapshot directory,
and load a new handle in the next session.

## Work offline in another R session

Once both the Python dependencies and model snapshots are present, start
a new R session with the Hub offline flag set before initializing
Python:

\
[`Sys.setenv`](https://rdrr.io/r/base/Sys.setenv.html)`(``HF_HUB_OFFLINE ``=`` ``"1"``, TRANSFORMERS_OFFLINE ``=`` ``"1"``)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
\
`cache_dir`` ``<-`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(`\
`  ``"HF_LOCAL_CACHE_DIR"``,`\
`  unset ``=`` ``tools``::`[`R_user_dir`](https://rdrr.io/r/tools/userdir.html)`(``"huggingfaceR"``, ``"cache"``)`\
`)`\
`path`` ``<-`` `[`hf_download_model`](https://farach.github.io/huggingfaceR/reference/hf_download_model.md)`(`\
`  ``"sentence-transformers/all-MiniLM-L6-v2"``,`\
`  revision ``=`` ``"1110a243fdf4706b3f48f1d95db1a4f5529b4d41"``,`\
`  cache_dir ``=`` ``cache_dir``,`\
`  local_files_only ``=`` ``TRUE`\
`)`\
`model`` ``<-`` `[`hf_load_local_model`](https://farach.github.io/huggingfaceR/reference/hf_load_local_model.md)`(``path``, task ``=`` ``"embed"``, local_files_only ``=`` ``TRUE``)`\
[`hf_embed_local`](https://farach.github.io/huggingfaceR/reference/hf_embed_local.md)`(``"This text stays on this computer."``, ``model``)`

An incomplete or missing cache fails explicitly; local prediction never
falls back to paid hosted inference. Cached files must remain available
at the same path. Offline model loading does not install missing Python
dependencies.

## Batch size and memory

`batch_size` controls the model’s inference batches, not the size of the
complete result returned to R. Embedding output is first transferred as
a matrix and then placed in a tibble list-column. At 100,000 texts and
384 dimensions, each double-precision representation needs about 293
MiB, before model memory and other allocations.

For larger corpora, reuse the loaded handle but process smaller R-side
chunks. Write each result to disk or pass it to a downstream consumer
instead of retaining every embedding in memory. This small example only
records row counts:

\
`indices`` ``<-`` `[`split`](https://rdrr.io/r/base/split.html)`(`[`seq_along`](https://rdrr.io/r/base/seq.html)`(``sentences``)``, `[`ceiling`](https://rdrr.io/r/base/Round.html)`(`[`seq_along`](https://rdrr.io/r/base/seq.html)`(``sentences``)`` ``/`` ``2L``)``)`\
[`vapply`](https://rdrr.io/r/base/lapply.html)`(``indices``, ``function``(``index``)`` ``{`\
`  ``batch`` ``<-`` `[`hf_embed_local`](https://farach.github.io/huggingfaceR/reference/hf_embed_local.md)`(``sentences``[``index``]``, ``embedding_model``)`\
`  ``# Process or persist this batch here before moving to the next chunk.`\
`  `[`nrow`](https://rdrr.io/r/base/nrow.html)`(``batch``)`\
`}``, `[`integer`](https://rdrr.io/r/base/integer.html)`(``1``)``)`

## Profiling the local workflow

The developer profiler compares an installed baseline with the
refactored package on the same runner, using the same cached weights,
Python environment, and two PyTorch CPU threads. It warms the models
before measurement, records seven inference repetitions for batches of
1, 32, and 256 texts, and compares the public API and prediction values.
The code comparison allows one change. The encoder passes text by
position so it works with both the old `sentences` argument and its
newer name, `inputs`.

The Python-native timing excludes transfer to R and tidy result
construction. R allocation measurements do not include Python/PyTorch
memory and are **not** peak process memory. Shared-runner timings are
descriptive, not a promise of performance on another machine or evidence
of a statistically established speedup. The profiling artifacts also
contain R-only result-shaping measurements and
[`Rprof()`](https://rdrr.io/r/utils/Rprof.html) call summaries.

\
`profile_dir`` ``<-`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_LOCAL_PROFILE_DIR"``)`\
`if`` ``(`[`nzchar`](https://rdrr.io/r/base/nchar.html)`(``profile_dir``)``)`` ``{`\
`  ``timing`` ``<-`` `[`read.csv`](https://rdrr.io/r/utils/read.table.html)`(`[`file.path`](https://rdrr.io/r/base/file.path.html)`(``profile_dir``, ``"comparison.csv"``)``)`\
`  ``timing`` ``<-`` ``timing``[``timing``$``method`` `[`%in%`](https://rdrr.io/r/base/match.html)` `[`c`](https://rdrr.io/r/base/c.html)`(``"wrapper"``, ``"cached_hub_load"``)``, ``]`\
`  `[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`    task ``=`` ``timing``$``task``,`\
`    operation ``=`` ``timing``$``method``,`\
`    texts ``=`` ``timing``$``n_texts``,`\
`    baseline_ms ``=`` `[`round`](https://rdrr.io/r/base/Round.html)`(``1000`` ``*`` ``timing``$``median_s_baseline``, ``2``)``,`\
`    refactored_ms ``=`` `[`round`](https://rdrr.io/r/base/Round.html)`(``1000`` ``*`` ``timing``$``median_s_refactored``, ``2``)`\
`  ``)`\
`}`

`scripts/profile-local-models.R` writes the measurements, environment
metadata, and profiles. `scripts/compare-local-profiles.R` checks the
two runs and produces the comparison table. The CI workflow pins the
baseline commit explicitly; change that reference deliberately when
adopting a new performance baseline.

## Reproduce this document

Rendering is opt-in so ordinary package checks do not install Python or
download models. From an installation containing these functions, set
`HF_RUN_LOCAL_EXAMPLES=true` and render this source:

\
[`Sys.setenv`](https://rdrr.io/r/base/Sys.setenv.html)`(``HF_RUN_LOCAL_EXAMPLES ``=`` ``"true"``)`\
`rmarkdown``::`[`render`](https://pkgs.rstudio.com/rmarkdown/reference/render.html)`(``"vignettes/local-models.Rmd"``)`

The repository’s `scripts/test-local-models.R` independently exercises
downloads, real predictions, output shapes, missing values, and cached
offline reuse in a fresh R process. It also rejects an incomplete
embedding snapshot. Its online and offline modes compare numeric
outputs.

\
`metadata`` ``<-`` ``reticulate``::`[`import`](https://rstudio.github.io/reticulate/reference/import.html)`(``"importlib.metadata"``)`\
`python_packages`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"torch"``, ``"transformers"``, ``"sentence-transformers"``, ``"huggingface-hub"``, ``"numpy"`\
`)`\
[`data.frame`](https://rdrr.io/r/base/data.frame.html)`(`\
`  component ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"R"``, ``"huggingfaceR"``, ``"reticulate"``, ``python_packages``)``,`\
`  version ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    `[`as.character`](https://rdrr.io/r/base/character.html)`(`[`getRversion`](https://rdrr.io/r/base/numeric_version.html)`(``)``)``,`\
`    `[`as.character`](https://rdrr.io/r/base/character.html)`(`[`packageVersion`](https://rdrr.io/r/utils/packageDescription.html)`(``"huggingfaceR"``)``)``,`\
`    `[`as.character`](https://rdrr.io/r/base/character.html)`(`[`packageVersion`](https://rdrr.io/r/utils/packageDescription.html)`(``"reticulate"``)``)``,`\
`    `[`vapply`](https://rdrr.io/r/base/lapply.html)`(``python_packages``, ``metadata``$``version``, `[`character`](https://rdrr.io/r/base/character.html)`(``1``)``)`\
`  ``)`\
`)`\
[`cat`](https://rdrr.io/r/base/cat.html)`(`[`sprintf`](https://rdrr.io/r/base/sprintf.html)`(`\
`  ``"Executed: %d embeddings with %d dimensions; %d classifications.\n"``,`\
`  `[`nrow`](https://rdrr.io/r/base/nrow.html)`(``embeddings``)``, ``embeddings``$``n_dims``[``1``]``, `[`nrow`](https://rdrr.io/r/base/nrow.html)`(``classification``)`\
`)``)`
