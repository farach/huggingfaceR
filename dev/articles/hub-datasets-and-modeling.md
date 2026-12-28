# Hub Discovery, Datasets, and Tidymodels Integration

``` r

library(huggingfaceR)
library(dplyr)
```

Hosted inference can incur charges. Run calls individually. Model
outputs and provider availability can change.

## Introduction

This guide uses public Hub data to plan a download, inspect class
balance and prepare a sentiment model. Start with the public data
checks. The optional prediction steps require a compatible inference
provider.

## Which identifier do you need?

Suppose you want to find models that mention IMDb in their training
metadata. First check the dataset tags. To read the reviews themselves,
search for the dataset repository instead. These public lookups run in R
without starting Python.

``` r

tags <- hf_list_datasets("imdb")
tags
repos <- hf_search_datasets(search = "imdb", limit = 5)
repos$dataset_id
```

A tag such as `dataset:stanfordnlp/imdb` belongs in a model filter. Use
`stanfordnlp/imdb` as the repository ID in
[`hf_load_dataset()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_dataset.md).
A tag records a metadata claim. You still need to check the model card
for the split and preprocessing details.

### Look up a model and its author

``` r

authors <- hf_list_authors("^distilbert$")
ids <- hf_list_models("^distilbert/distilbert-base-uncased$")
authors
ids$model
```

The author lookup returns a character vector. The model lookup returns a
tibble with a `model` column. An omitted pattern or a complex regular
expression may scan the whole model catalog. Use
[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md)
with a limit if you only need a few matches.

### Choose language, library and license filters

``` r

languages <- hf_list_languages("^English$")
libraries <- hf_list_libraries("^Transformers$")
licenses <- hf_list_licenses("^MIT$")
list(languages = languages, libraries = libraries, licenses = licenses)
```

The helpers match IDs and labels without regard to case. An exact label
can match several IDs. Inspect `languages` before choosing a code.
Preserve the prefix in a license ID such as `license:mit` when passing
it to `tags`. Read the license for the model before using it.

``` r

models <- hf_search_models(
  language = "en", library = "transformers", tags = "license:mit", limit = 5
)
models[c("model_id", "task")]
```

## Searching Models

### By Task

[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md)
queries the Hub and returns a tibble of matching models. The `task`
parameter filters by pipeline type. Counts and ordering can change
between requests. For a reproducible comparison, record the query,
retrieval date and returned rows.

``` r

# Text classification models
hf_search_models(task = "text-classification", limit = 10)

# Embedding models
hf_search_models(task = "feature-extraction", limit = 5)

# Text generation models
hf_search_models(task = "text-generation", limit = 5)
```

### By Author or Search Term

``` r

# Models from a specific organization
hf_search_models(author = "facebook", limit = 10)

# Free-text search
hf_search_models(search = "sentiment english", limit = 5)

# Combine filters
hf_search_models(
  task = "text-classification",
  search = "emotion",
  sort = "likes",
  limit = 5
)
```

### Sort search results

Results can be sorted by `"downloads"` or `"likes"`.

``` r

# Most downloaded fill-mask models
hf_search_models(
  task = "fill-mask",
  sort = "downloads",
  limit = 10
)

# Most liked text-generation models
hf_search_models(
  task = "text-generation",
  sort = "likes",
  limit = 10
)
```

### From Discovery to Usage

A search result identifies a repository. To use shared inference, look
for a model served by a compatible provider and check availability
first. The final call sends text to the provider and may incur a charge.

``` r

# Find a model
models <- hf_search_models(
  task = "text-classification", search = "emotion",
  inference_provider = "hf-inference"
)
stopifnot(nrow(models) > 0, hf_check_inference(models$model_id[1])$available)

# Use it for classification
hf_classify(
  "I'm so happy today!",
  model = models$model_id[1]
)
```

## Model Details

### Inspecting a Specific Model

[`hf_model_info()`](https://farach.github.io/huggingfaceR/dev/reference/hf_model_info.md)
returns detailed metadata for a single model, including its tags,
library, pipeline type, and download statistics.

``` r

info <- hf_model_info("BAAI/bge-small-en-v1.5")

# Key fields
info$pipeline_tag

info$downloads

info$tags
```

### Listing Available Tasks

[`hf_list_tasks()`](https://farach.github.io/huggingfaceR/dev/reference/hf_list_tasks.md)
returns all task types recognized by the Hub. Use the `pattern`
parameter to filter by regex.

``` r

# All tasks
hf_list_tasks()

# Only classification-related tasks
hf_list_tasks(pattern = "classification")
```

## Searching Datasets

[`hf_search_datasets()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_datasets.md)
queries the Hub’s dataset registry. The interface mirrors
[`hf_search_models()`](https://farach.github.io/huggingfaceR/dev/reference/hf_search_models.md).

``` r

# Find sentiment datasets
hf_search_datasets(search = "sentiment", limit = 5)

# Filter by task
hf_search_datasets(task = "text-classification", limit = 10)

# Sort by popularity
hf_search_datasets(search = "translation", sort = "likes", limit = 5)
```

## Plan a dataset download

Suppose you only need the labels in the IMDb test split. First find the
configuration name and check the dataset’s row count. The Croissant
record describes the dataset and its source.

``` r

dataset <- "stanfordnlp/imdb"
splits <- hf_dataset_splits(dataset)
splits
size <- hf_dataset_size(dataset)$size$dataset
size$num_rows
metadata <- hf_dataset_croissant(dataset)
metadata$name
```

The Parquet manifest lists one row per file. Sum its `size` column to
estimate the test split download in bytes. Check
`attr(shards, "partial")` before treating the manifest as complete.

``` r

shards <- hf_dataset_parquet("stanfordnlp/imdb", config = "plain_text")
test_files <- subset(shards, split == "test")
sum(test_files$size)
```

For a small sample, request rows directly. `columns` limits the fields
converted to R and keeps the provenance columns. With
`format = "parquet"` the client still downloads each required shard in
full.

``` r

sample_labels <- hf_load_dataset(
  "stanfordnlp/imdb", config = "plain_text", split = "test",
  columns = "label", limit = 20
)
table(sample_labels$label)
```

## Loading Datasets with hf_load_dataset()

### Basic Usage

[`hf_load_dataset()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_dataset.md)
fetches dataset rows from the Hub’s Datasets Server API and returns them
as a tibble. No Python or local downloads are required.

``` r

imdb <- hf_load_dataset("imdb", split = "train", limit = 100)
imdb
```

The function automatically resolves short dataset names (e.g., `"imdb"`
becomes `"stanfordnlp/imdb"`) and detects the appropriate configuration.

### Configs and Splits

Some datasets have multiple configurations (subsets). The `config`
parameter lets you specify which one to load. When omitted, the default
config is auto-detected.

``` r

# Explicitly specify a config
hf_load_dataset("stanfordnlp/imdb", split = "test", config = "plain_text", limit = 50)

# Different splits
train <- hf_load_dataset("imdb", split = "train", limit = 500)
test <- hf_load_dataset("imdb", split = "test", limit = 500)
```

`split` also supports Hugging Face slice syntax. This is useful when you
want the same subset notation used by the Python `datasets` package,
while still loading through the API-first R interface.

``` r

# First 10% of the train split, capped by the package-level limit
train_sample <- hf_load_dataset("imdb", split = "train[:10%]", limit = 500)

# Zero-based offsets 100 through 199 from the training split
train_window <- hf_load_dataset("imdb", split = "train[100:200]", limit = Inf)
```

### Pagination for Large Datasets

Use `offset` to paginate through large datasets in batches.

``` r

# First 1000 rows
batch1 <- hf_load_dataset("imdb", split = "train", limit = 1000, offset = 0)

# Next 1000 rows
batch2 <- hf_load_dataset("imdb", split = "train", limit = 1000, offset = 1000)

# Combine
full_data <- bind_rows(batch1, batch2)
```

### Whole Splits and Rate Limits

The dataset viewer returns at most 100 rows per request, and Hugging
Face caps how many requests you can send in each 5-minute window.
Anonymous requests get the lowest cap, so set a token with
[`hf_set_token()`](https://farach.github.io/huggingfaceR/dev/reference/hf_set_token.md).
[`hf_load_dataset()`](https://farach.github.io/huggingfaceR/dev/reference/hf_load_dataset.md)
sends up to `max_active` page requests at once (default 4), which
shortens the wait but does not reduce the number of requests.

For more than a few thousand rows, read the split’s Parquet export
instead. It needs the arrow package and usually one request per 500 MB
shard.

``` r

imdb_all <- hf_load_dataset("imdb", split = "train", limit = Inf,
                            format = "parquet")
```

### Search, Filter, and Summarize Without Loading

The dataset viewer can also search, filter, and summarize a split on the
server, so only the result is downloaded. Search and filter can refuse
anonymous requests, so set a token first.

``` r

# Which features work for these datasets?
hf_dataset_validity(c("stanfordnlp/imdb", "cornell-movie-review-data/rotten_tomatoes"))

# Full-text search
hf_dataset_search("cornell-movie-review-data/rotten_tomatoes", "dull", limit = 20)

# Rows that meet a SQL-style condition
hf_dataset_filter(
  "cornell-movie-review-data/rotten_tomatoes",
  where = "\"label\" = 1",
  limit = 50
)

# Per-column statistics, including label frequencies and length histograms
stats <- hf_dataset_statistics("cornell-movie-review-data/rotten_tomatoes")
stats$frequencies[[which(stats$column == "label")]]
```

### Dataset Metadata

[`hf_dataset_info()`](https://farach.github.io/huggingfaceR/dev/reference/hf_dataset_info.md)
returns metadata about a dataset without downloading any rows.

``` r

info <- hf_dataset_info("imdb")
names(info)
```

## Tidymodels Integration with step_hf_embed()

### The Recipe Step

[`step_hf_embed()`](https://farach.github.io/huggingfaceR/dev/reference/step_hf_embed.md)
is a tidymodels recipe step that converts text columns into embedding
features during the
[`prep()`](https://recipes.tidymodels.org/reference/prep.html)/[`bake()`](https://recipes.tidymodels.org/reference/bake.html)
workflow. Each text column is replaced by numeric columns named
`{column}_emb_1`, `{column}_emb_2`, …, `{column}_emb_384` (one per
embedding dimension).

``` r

library(tidymodels)

# Sample data
train_data <- tibble(
  text = c(
    "This movie was fantastic, truly moving",
    "Terrible acting and boring plot",
    "A masterpiece of modern cinema",
    "Waste of time, do not watch",
    "Beautiful story and great performances",
    "Dull and predictable from start to finish"
  ),
  sentiment = factor(c("pos", "neg", "pos", "neg", "pos", "neg"))
)

# Define a recipe with embedding features
rec <- recipe(sentiment ~ text, data = train_data) |>
  step_hf_embed(text)

# Prep computes column metadata
rec_prepped <- prep(rec)

# Bake generates the actual embeddings
baked <- bake(rec_prepped, new_data = train_data)
head(grep("^text_emb_", names(baked), value = TRUE), 5)
dim(baked)
```

### Check both classes before fitting a sentiment model

The first 200 training reviews and first 50 test reviews in the IMDb
data we checked all had label 0. A classifier fitted to those rows would
never see a positive example.

This public step uses `arrow` to read both full splits before sampling.
Sampling within labels gives each class equal weight in this example.
Run these checks before spending anything on inference.

``` r

set.seed(42)
sample_reviews <- function(split, per_label) {
  reviews <- hf_load_dataset(
    "stanfordnlp/imdb", config = "plain_text", split = split,
    limit = Inf, format = "parquet", columns = c("text", "label")
  )
  stopifnot(setequal(unique(reviews$label), 0:1))
  reviews |>
    distinct(text, .keep_all = TRUE) |>
    group_by(label) |>
    slice_sample(n = per_label) |>
    ungroup() |>
    transmute(text, sentiment = factor(label, 0:1, c("neg", "pos")))
}

imdb_train <- sample_reviews("train", 100)
imdb_test <- sample_reviews("test", 25)
stopifnot(all(table(imdb_train$sentiment) == 100),
          all(table(imdb_test$sentiment) == 25),
          !any(imdb_test$text %in% imdb_train$text))
table(imdb_train$sentiment)
table(imdb_test$sentiment)
```

The sample contains 100 negative and 100 positive training reviews, plus
25 of each for testing. This is a teaching sample. For a deployment
estimate, evaluate on data that reflect the intended mix of reviews.

### Fit on training reviews and check held-out predictions

Hosted embeddings send review text to a provider and can incur charges.
The recipe estimates five principal components on the training data so
the regression has fewer predictors than training observations. Five is
an illustrative choice. Tune it using training resamples only.

``` r

library(tidymodels)
embedding_recipe <- recipe(sentiment ~ text, data = imdb_train) |>
  step_hf_embed(text) |>
  step_zv(all_numeric_predictors()) |>
  step_pca(all_numeric_predictors(), num_comp = 5)

wf <- workflow() |>
  add_recipe(embedding_recipe) |>
  add_model(logistic_reg() |> set_engine("glm"))

fitted_wf <- fit(wf, data = imdb_train)
predictions <- predict(fitted_wf, new_data = imdb_test) |>
  bind_cols(imdb_test)
stopifnot(nrow(predictions) == nrow(imdb_test),
          !anyNA(predictions$.pred_class))
conf_mat(predictions, truth = sentiment, estimate = .pred_class)
```

The diagonal counts correct classifications. Inspect the off-diagonal
cells separately to see which type of mistake the model makes.

### Using a Different Embedding Model

The `model` parameter in
[`step_hf_embed()`](https://farach.github.io/huggingfaceR/dev/reference/step_hf_embed.md)
specifies which embedding model to use. Different models may produce
different feature quality depending on the domain.

``` r

# Higher-dimensional embeddings
recipe(sentiment ~ text, data = train_data) |>
  step_hf_embed(text, model = "BAAI/bge-base-en-v1.5")  # 768 dims
```

### Inspecting and Tuning the Step

[`tidy()`](https://generics.r-lib.org/reference/tidy.html) extracts the
step’s configuration, and
[`tunable()`](https://generics.r-lib.org/reference/tunable.html) reports
which parameters support tuning.

``` r

# View step configuration
tidy(rec_prepped, number = 1)

# Check tunable parameters
tunable(rec_prepped$steps[[1]])
```

### Avoid repeated inference

[`step_hf_embed()`](https://farach.github.io/huggingfaceR/dev/reference/step_hf_embed.md)
stores the recipe configuration. Baking new rows calls the embedding
service again. For repeated model fits with the same fixed embedding
model, save the vectors with their row IDs and model revision. Keep the
two splits separate. Fit preprocessing and the classifier on training
rows only.

## See Also

- [Getting
  Started](https://farach.github.io/huggingfaceR/dev/articles/getting-started.md)
  – installation and authentication.
- [Embeddings, Similarity, and Semantic
  Search](https://farach.github.io/huggingfaceR/dev/articles/embeddings-and-similarity.md)
  – understanding embeddings, similarity, and unsupervised analysis.
- [Text
  Classification](https://farach.github.io/huggingfaceR/dev/articles/text-classification.md)
  – direct API-based classification without training a model.
