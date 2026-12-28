# Embeddings, Similarity, and Semantic Search

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`

Hosted inference can incur charges. Run calls individually. Model
outputs and provider availability can change.

## Introduction

Text embeddings are dense numeric vectors that represent the semantic
content of text. Sentences with similar meanings produce vectors that
are close together in high-dimensional space, even if they use different
words. This property makes embeddings useful for similarity search,
clustering, topic modeling, and as features for machine learning.

huggingfaceR provides a complete embedding workflow: generate vectors
with
[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md),
measure similarity with
[`hf_similarity()`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md),
search with
[`hf_nearest_neighbors()`](https://farach.github.io/huggingfaceR/reference/hf_nearest_neighbors.md),
cluster with
[`hf_cluster_texts()`](https://farach.github.io/huggingfaceR/reference/hf_cluster_texts.md),
extract topics with
[`hf_extract_topics()`](https://farach.github.io/huggingfaceR/reference/hf_extract_topics.md),
and compare cluster membership with known topics.

## Generating Embeddings with hf_embed()

### Basic Usage

[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)
accepts a character vector and returns a tibble with three columns:
`text`, `embedding` (a list-column of numeric vectors), and `n_dims`
(the dimensionality of each vector).

\
`sentences`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"Machine learning is transforming healthcare"``,`\
`  ``"Deep learning models require large datasets"``,`\
`  ``"The weather forecast predicts rain tomorrow"``,`\
`  ``"Clinical trials use statistical methods"``,`\
`  ``"It will be sunny next week"`\
`)`\
\
`embeddings`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(``sentences``)`\
`embeddings`

### Accessing the Vectors

Each embedding is stored as a numeric vector inside the list-column. You
can extract individual vectors or convert the entire set to a matrix.

\
`# Single vector`\
`embeddings``$``embedding``[[``1``]``]`\
\
`# Convert to a matrix (rows = texts, columns = dimensions)`\
`emb_matrix`` ``<-`` `[`do.call`](https://rdrr.io/r/base/do.call.html)`(``rbind``, ``embeddings``$``embedding``)`\
[`dim`](https://rdrr.io/r/base/dim.html)`(``emb_matrix``)`

### Choosing a Model

The default model (`BAAI/bge-small-en-v1.5`) produces 384-dimensional
embeddings and offers a compact representation of English text. You can
specify any feature-extraction model that is available on the Hugging
Face Inference API. Not every model on the Hub is served by the
Inference API — use `hf_check_inference(model_id)` to verify before
switching models.

\
`# Use a different embedding model`\
`embeddings_alt`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(`\
`  ``sentences``,`\
`  model ``=`` ``"BAAI/bge-base-en-v1.5"``  ``# 768 dimensions`\
`)`

| Model | Dimensions | Characteristics |
|----|----|----|
| `BAAI/bge-small-en-v1.5` | 384 | English, package default |
| `BAAI/bge-base-en-v1.5` | 768 | English, twice as many dimensions as the default |
| `intfloat/multilingual-e5-small` | 384 | Multilingual support |

## Choose an embedding route and format

Use `api = "router"` to send several texts to the versioned embeddings
endpoint. The provider may return vectors out of order. The package uses
their indices to put them back and reserves a row for each missing
input.

\
`queries`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(``"reset a password"``, ``NA``, ``"change my password"``)`\
`encoded`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(``queries``, model ``=`` ``"Qwen/Qwen3-Embedding-8B"``, api ``=`` ``"router"``)`\
`encoded``[`[`c`](https://rdrr.io/r/base/c.html)`(``"text"``, ``"n_dims"``)``]`\
[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``encoded``[``!`[`is.na`](https://rdrr.io/r/base/NA.html)`(``encoded``$``text``)``, ``]``)`

### Request 256 dimensions on a dedicated GPU

Use [`hf_with_endpoint()` for a temporary
GPU](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html#embeddings)
to serve `Qwen/Qwen3-Embedding-8B` with Text Embeddings Inference on one
NVIDIA L4. At the tested rate of USD 0.80/hour, 15 billable minutes cost
USD 0.20. Check the displayed price before creating the endpoint.

For a reusable deployment, obtain the base URL from R with
`hf_wait_endpoint("my-embeddings")$url` or copy it from your dashboard.
Only use a deployment you trust with your token and text.
[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)
appends `/v1/embeddings` and decodes the Base64 response into numeric
vectors. Use the same model and dimension for documents and queries.

\
[`Sys.setenv`](https://rdrr.io/r/base/Sys.setenv.html)`(``HF_EMBEDDING_ENDPOINT ``=`` `[`trimws`](https://rdrr.io/r/base/trimws.html)`(`[`readline`](https://rdrr.io/r/base/readline.html)`(``"Embedding endpoint URL: "``)``)``)`

\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nzchar`](https://rdrr.io/r/base/nchar.html)`(`[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_EMBEDDING_ENDPOINT"``)``)``)`\
`compact`` ``<-`` `[`hf_embed`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)`(`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``"bank transfer"``, ``"wire payment"``)``, model ``=`` ``"Qwen/Qwen3-Embedding-8B"``,`\
`  api ``=`` ``"router"``, dimensions ``=`` ``256L``, encoding_format ``=`` ``"base64"``,`\
`  endpoint_url ``=`` `[`Sys.getenv`](https://rdrr.io/r/base/Sys.getenv.html)`(``"HF_EMBEDDING_ENDPOINT"``)`\
`)`\
`compact``[`[`c`](https://rdrr.io/r/base/c.html)`(``"text"``, ``"n_dims"``)``]`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`identical`](https://rdrr.io/r/base/identical.html)`(`[`lengths`](https://rdrr.io/r/base/lengths.html)`(``compact``$``embedding``)``, `[`c`](https://rdrr.io/r/base/c.html)`(``256L``, ``256L``)``)``)`

For a deployment you own, [pause or delete it from
R](https://farach.github.io/huggingfaceR/articles/dedicated-inference-endpoints.html#shutdown)
and verify that it is paused or gone. Then clear the local URL with
`Sys.unsetenv("HF_EMBEDDING_ENDPOINT")`. Clearing it alone leaves the
GPU running.

## Pairwise Similarity with hf_similarity()

[`hf_similarity()`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)
computes cosine similarity between all pairs of embeddings. A similarity
of 1 means the vectors point in the same direction. Zero means the
vectors are perpendicular. Neither value, by itself, determines what the
texts mean.

### Check the calculation offline

These constructed vectors show what changes when you double the length
of a vector or change its direction. No model is involved.

\
`vectors`` ``<-`` ``tibble``::`[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"east"``, ``"twice as far east"``, ``"north"``)``,`\
`  embedding ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``1``, ``0``)``, `[`c`](https://rdrr.io/r/base/c.html)`(``2``, ``0``)``, `[`c`](https://rdrr.io/r/base/c.html)`(``0``, ``1``)``)`\
`)`\
`pairs`` ``<-`` ``huggingfaceR``::`[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``vectors``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`identical`](https://rdrr.io/r/base/identical.html)`(``pairs``$``similarity``, `[`c`](https://rdrr.io/r/base/c.html)`(``1``, ``0``, ``0``)``)``)`\
`knitr``::`[`kable`](https://rdrr.io/pkg/knitr/man/kable.html)`(``pairs``, col.names ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"First vector"``, ``"Second vector"``, ``"Cosine"``)``,`\
`             caption ``=`` ``"Doubling length preserves direction."``)`

| First vector      | Second vector     | Cosine |
|:------------------|:------------------|-------:|
| east              | twice as far east |      1 |
| east              | north             |      0 |
| twice as far east | north             |      0 |

Doubling length preserves direction. {.table}

### Compare the five sentences

\
[`hf_similarity`](https://farach.github.io/huggingfaceR/reference/hf_similarity.md)`(``embeddings``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(`[`desc`](https://dplyr.tidyverse.org/reference/desc.html)`(``similarity``)``)`

Read the top pairs and check whether they match your own relevance
judgments. Use the same model and settings for all vectors.

## Tidytext Integration: hf_embed_text()

For data frame workflows,
[`hf_embed_text()`](https://farach.github.io/huggingfaceR/reference/hf_embed_text.md)
adds embeddings directly to an existing tibble. This is the recommended
entry point when you already have structured data.

### Embedding a Data Frame

\
`docs`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  doc_id ``=`` ``1``:``6``,`\
`  category ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"tech"``, ``"tech"``, ``"food"``, ``"food"``, ``"travel"``, ``"travel"``)``,`\
`  text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    ``"Neural networks power modern AI systems"``,`\
`    ``"Cloud computing enables scalable applications"``,`\
`    ``"Fresh pasta requires only flour and eggs"``,`\
`    ``"Sourdough bread needs a mature starter"``,`\
`    ``"Tokyo offers incredible street food and temples"``,`\
`    ``"The Swiss Alps provide world-class hiking trails"`\
`  ``)`\
`)`\
\
`docs_embedded`` ``<-`` ``docs`` ``|>`\
`  `[`hf_embed_text`](https://farach.github.io/huggingfaceR/reference/hf_embed_text.md)`(``text``)`

The result retains all original columns and adds `embedding` and
`n_dims`.

### Semantic Search with hf_nearest_neighbors()

Find the documents most similar to a query string. The function embeds
the query, computes cosine similarity against all documents, and returns
the top matches.

\
`docs_embedded`` ``|>`\
`  `[`hf_nearest_neighbors`](https://farach.github.io/huggingfaceR/reference/hf_nearest_neighbors.md)`(``"artificial intelligence applications"``, k ``=`` ``3``)`

This pattern is useful for FAQ matching, document retrieval, and
recommendation systems.

## Clustering with hf_cluster_texts()

[`hf_cluster_texts()`](https://farach.github.io/huggingfaceR/reference/hf_cluster_texts.md)
performs k-means clustering on the embedding vectors, grouping
semantically similar texts together. The data must already have an
`embedding` column (from
[`hf_embed_text()`](https://farach.github.io/huggingfaceR/reference/hf_embed_text.md)
or
[`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md)).

\
`articles`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  id ``=`` ``1``:``12``,`\
`  text ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    ``# Technology cluster`\
`    ``"New AI chip doubles processing speed"``,`\
`    ``"Quantum computing reaches error correction milestone"``,`\
`    ``"Open-source language model rivals proprietary alternatives"``,`\
`    ``"Cybersecurity threats increase with IoT adoption"``,`\
`    ``# Health cluster`\
`    ``"Mediterranean diet linked to reduced heart disease risk"``,`\
`    ``"New gene therapy shows promise for rare blood disorders"``,`\
`    ``"Sleep quality affects cognitive performance in older adults"``,`\
`    ``"Vaccine development accelerates with mRNA technology"``,`\
`    ``# Environment cluster`\
`    ``"Arctic ice loss accelerates beyond model predictions"``,`\
`    ``"Renewable energy capacity surpasses coal globally"``,`\
`    ``"Ocean acidification threatens coral reef ecosystems"``,`\
`    ``"Urban forests reduce city temperatures by up to 5 degrees"`\
`  ``)`\
`)`\
\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``42``)`\
`clustered`` ``<-`` ``articles`` ``|>`\
`  `[`hf_embed_text`](https://farach.github.io/huggingfaceR/reference/hf_embed_text.md)`(``text``)`` ``|>`\
`  `[`hf_cluster_texts`](https://farach.github.io/huggingfaceR/reference/hf_cluster_texts.md)`(``k ``=`` ``3``)`\
\
`clustered`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``id``, ``text``, ``cluster``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(``cluster``)`

The resulting `cluster` column assigns each text to a group. Check how
well the groups match known topics below.

## Topic Extraction with hf_extract_topics()

[`hf_extract_topics()`](https://farach.github.io/huggingfaceR/reference/hf_extract_topics.md)
runs k-means and counts words in each group. It needs `tidytext`. Reuse
the saved vectors to avoid another inference call. The function
reclusters the data, so its group numbers may differ from the earlier
fit.

\
[`set.seed`](https://rdrr.io/r/base/Random.html)`(``42``)`\
`topics`` ``<-`` `[`hf_extract_topics`](https://farach.github.io/huggingfaceR/reference/hf_extract_topics.md)`(``clustered``, text_col ``=`` ``"text"``, k ``=`` ``3``, top_n ``=`` ``5``)`\
`topics``[`[`c`](https://rdrr.io/r/base/c.html)`(``"cluster"``, ``"topic_terms"``)``]`

Each row lists frequent words for one group. Common words can appear in
several groups. Read some of the original headlines before naming a
topic.

## Do the groups match the topics?

The twelve headlines above are synthetic. Their order gives us four
examples each of technology, health and environment. Cross-tabulate
those labels against the fitted clusters to see which groups overlap.

\
`topic`` ``<-`` `[`rep`](https://rdrr.io/r/base/rep.html)`(`[`c`](https://rdrr.io/r/base/c.html)`(``"Technology"``, ``"Health"``, ``"Environment"``)``, each ``=`` ``4``)`\
[`table`](https://rdrr.io/r/base/table.html)`(``topic``, ``clustered``$``cluster``, useNA ``=`` ``"ifany"``)`

Read across a row to see whether one topic splits across clusters. Read
down a column to see whether several topics share a cluster. Cluster
numbers are arbitrary. These twelve examples illustrate a diagnostic and
cannot establish performance on future headlines.

For a larger collection,
[`hf_embed_umap()`](https://farach.github.io/huggingfaceR/reference/hf_embed_umap.md)
can help you explore local neighborhoods. It embeds the text again,
which may incur charges. Check apparent groupings against the original
vectors before interpreting them.

## Processing at Scale

For a small collection you can inspect each result directly. For
production workloads with thousands or millions of texts, huggingfaceR
provides batch processing functions that use parallel requests and disk
checkpointing. \### Parallel Processing with hf_embed_batch()

[`hf_embed_batch()`](https://farach.github.io/huggingfaceR/reference/hf_embed_batch.md)
sends multiple API requests in parallel, which can reduce elapsed time
within provider rate limits. The `max_active` parameter controls how
many concurrent requests to allow.

\
`# Try the twelve articles above before sending your own data.`\
`large_corpus`` ``<-`` ``articles``$``text`\
`# For one text per line, use large_corpus <- readLines("corpus.txt")`\
`results`` ``<-`` `[`hf_embed_batch`](https://farach.github.io/huggingfaceR/reference/hf_embed_batch.md)`(`\
` ``large_corpus``,`\
` batch_size ``=`` ``100``,   ``# texts per API request`\
` max_active ``=`` ``10``,    ``# concurrent requests`\
` progress ``=`` ``TRUE`\
`)`\
\
`# Results include error tracking`\
`results`\
`# Check for any failed requests`\
`failed`` ``<-`` ``results`` ``|>`` `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``.error``)`

The output includes `.input_idx` (original position), `.error` (whether
the request failed), and `.error_msg` (error details). This makes it
easy to identify and retry failed texts.

### Chunked Processing with hf_embed_chunks()

For very large datasets,
[`hf_embed_chunks()`](https://farach.github.io/huggingfaceR/reference/hf_embed_chunks.md)
writes results to disk in parquet format as it processes. This provides
resilience against interruptions – if processing stops, you can resume
where you left off.

\
`# Process a large dataset with disk checkpoints`\
[`hf_embed_chunks`](https://farach.github.io/huggingfaceR/reference/hf_embed_chunks.md)`(`\
`  ``large_corpus``,`\
`  output_dir ``=`` ``"embeddings_output"``,`\
`  chunk_size ``=`` ``1000``,   ``# texts per disk file`\
`  batch_size ``=`` ``100``,    ``# texts per API request`\
`  max_active ``=`` ``10``,     ``# concurrent requests`\
`  resume ``=`` ``TRUE`\
`)`\
\
`# Read all chunks back into memory`\
`all_embeddings`` ``<-`` `[`hf_read_chunks`](https://farach.github.io/huggingfaceR/reference/hf_read_chunks.md)`(``"embeddings_output"``)`

If processing is interrupted (network issue, rate limit, etc.), simply
run the same command again with `resume = TRUE`. Already-completed
chunks are skipped automatically.

### When to Use Each Function

| Function | Use Case |
|----|----|
| [`hf_embed()`](https://farach.github.io/huggingfaceR/reference/hf_embed.md) | Interactive exploration |
| [`hf_embed_batch()`](https://farach.github.io/huggingfaceR/reference/hf_embed_batch.md) | Parallel calls with results that fit in memory |
| [`hf_embed_chunks()`](https://farach.github.io/huggingfaceR/reference/hf_embed_chunks.md) | Jobs that need checkpoints and resume |

## See Also

- [Getting
  Started](https://farach.github.io/huggingfaceR/articles/getting-started.md)
  – installation and authentication.
- [Hub Discovery, Datasets, and Tidymodels
  Integration](https://farach.github.io/huggingfaceR/articles/hub-datasets-and-modeling.md)
  – using embeddings as features in supervised learning pipelines.
