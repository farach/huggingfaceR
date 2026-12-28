# Working with the Hub: Download, Upload, and Share

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`

The public downloads and searches work without a token. Run the account
and write examples separately only when you need to modify a repository.

## Inspect your token

Hub write operations require a write-scoped token.
[`hf_whoami()`](https://farach.github.io/huggingfaceR/reference/hf_whoami.md)
now includes token metadata so you can confirm the active token before
creating repositories or uploading files.

\
[`hf_whoami`](https://farach.github.io/huggingfaceR/reference/hf_whoami.md)`(``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``name``, ``token_name``, ``token_role``, ``billing_mode``, ``is_pro``)`

To check available credits, call
[`hf_get_credits()`](https://farach.github.io/huggingfaceR/reference/hf_get_credits.md).
The default is your personal account. Pass `organization` explicitly to
inspect an organization, even if you set `HF_BILL_TO`. Keep account
details out of published reports.

\
`balance`` ``<-`` `[`hf_get_credits`](https://farach.github.io/huggingfaceR/reference/hf_get_credits.md)`(``)`\
`balance``$``balanceUsd`\
`balance``$``billingMode`

## Download files

Use
[`hf_list_repo_files()`](https://farach.github.io/huggingfaceR/reference/hf_list_repo_files.md)
to inspect a repository tree, then download specific files with
[`hf_hub_download()`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md).

\
`files`` ``<-`` `[`hf_list_repo_files`](https://farach.github.io/huggingfaceR/reference/hf_list_repo_files.md)`(``"BAAI/bge-small-en-v1.5"``, recursive ``=`` ``FALSE``)`\
`files`\
\
`readme`` ``<-`` `[`hf_hub_download`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md)`(``"BAAI/bge-small-en-v1.5"``, ``"README.md"``)`\
[`readLines`](https://rdrr.io/r/base/readLines.html)`(``readme``, n ``=`` ``5``)`

Dataset and Space repositories use the same interface:

\
[`hf_list_repo_files`](https://farach.github.io/huggingfaceR/reference/hf_list_repo_files.md)`(``"stanfordnlp/imdb"``, repo_type ``=`` ``"dataset"``, recursive ``=`` ``FALSE``)`

For a large repository, point `path` at a subdirectory and set `limit`.
The client follows pages until it reaches that limit or runs out of
files.

\
`parts`` ``<-`` `[`hf_list_repo_files`](https://farach.github.io/huggingfaceR/reference/hf_list_repo_files.md)`(`\
`  ``"stanfordnlp/imdb"``, repo_type ``=`` ``"dataset"``, revision ``=`` ``"main"``,`\
`  path ``=`` ``"plain_text"``, limit ``=`` ``2`\
`)`\
`parts``[`[`c`](https://rdrr.io/r/base/c.html)`(``"path"``, ``"size"``)``]`

## Search Spaces and papers

\
[`hf_search_spaces`](https://farach.github.io/huggingfaceR/reference/hf_search_spaces.md)`(``"chat"``, limit ``=`` ``5``)`\
[`hf_search_papers`](https://farach.github.io/huggingfaceR/reference/hf_search_papers.md)`(``"transformers"``, limit ``=`` ``5``)`

Search for Spaces linked to a model and papers ranked by a search
phrase. Results depend on what authors have linked and indexed.

\
`spaces`` ``<-`` `[`hf_search_spaces`](https://farach.github.io/huggingfaceR/reference/hf_search_spaces.md)`(``models ``=`` ``"black-forest-labs/FLUX.1-dev"``, limit ``=`` ``3``)`\
`papers`` ``<-`` `[`hf_search_papers`](https://farach.github.io/huggingfaceR/reference/hf_search_papers.md)`(``"sentence embeddings"``, limit ``=`` ``3``)`\
`spaces`\
`papers`

## Choose providers before batch jobs

[`hf_list_providers()`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md)
reports which Inference Providers serve a model. Coverage comes from the
Hub’s provider mapping, so it works for every model and task, and is
enriched with router pricing and capability flags for chat models.

\
`providers`` ``<-`` `[`hf_list_providers`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md)`(``"Qwen/Qwen2.5-72B-Instruct"``)`\
\
`providers`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``status`` ``==`` ``"live"``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(``input_price``, ``output_price``)`

Task models such as embedding or classification models are covered too,
though they carry no router pricing metrics. Always filter on
`status == "live"`: a provider can appear in the mapping with
`status == "error"` while it is temporarily unavailable.

\
[`hf_list_providers`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md)`(``"BAAI/bge-small-en-v1.5"``)`

[`hf_check_inference()`](https://farach.github.io/huggingfaceR/reference/hf_check_inference.md)
remains a convenient one-call availability summary.

\
[`hf_check_inference`](https://farach.github.io/huggingfaceR/reference/hf_check_inference.md)`(``"BAAI/bge-small-en-v1.5"``)`

## Guarded writes

Write operations are intentionally explicit. They require
`confirm = TRUE`, a write-scoped token, and safe defaults that avoid
accidental overwrites. The upload helper supports regular Git files and
basic Git LFS transfers. Use a client with multipart LFS or Xet support
when the repository requires it.

\
`repo_id`` ``<-`` `[`paste0`](https://rdrr.io/r/base/paste.html)`(`[`hf_whoami`](https://farach.github.io/huggingfaceR/reference/hf_whoami.md)`(``)``$``name``, ``"/"``, `[`basename`](https://rdrr.io/r/base/basename.html)`(`[`tempfile`](https://rdrr.io/r/base/tempfile.html)`(``"analysis-results-"``)``)``)`\
\
[`hf_create_repo`](https://farach.github.io/huggingfaceR/reference/hf_create_repo.md)`(`\
`  ``repo_id``,`\
`  repo_type ``=`` ``"dataset"``,`\
`  private ``=`` ``TRUE``,`\
`  exist_ok ``=`` ``FALSE``,`\
`  confirm ``=`` ``TRUE`\
`)`\
\
`results`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  id ``=`` ``1``:``3``,`\
`  label ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"positive"``, ``"neutral"``, ``"negative"``)`\
`)`\
\
[`hf_push_dataset`](https://farach.github.io/huggingfaceR/reference/hf_push_dataset.md)`(`\
`  ``results``,`\
`  ``repo_id``,`\
`  path_in_repo ``=`` ``"results.csv"``,`\
`  commit_message ``=`` ``"Upload analysis results"``,`\
`  confirm ``=`` ``TRUE`\
`)`

Only run the next chunk for the temporary dataset you just created.
Check `repo_id` first. Deletion is permanent and
[`hf_delete_repo()`](https://farach.github.io/huggingfaceR/reference/hf_delete_repo.md)
refuses to run when `CI=true`.

\
[`hf_delete_repo`](https://farach.github.io/huggingfaceR/reference/hf_delete_repo.md)`(``repo_id``, repo_type ``=`` ``"dataset"``, confirm ``=`` ``TRUE``)`
