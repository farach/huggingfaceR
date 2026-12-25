# Inspect a Dataset Before Downloading It

Discover available splits, measure their size, inspect Parquet shards or
retrieve a machine-readable Croissant description. None loads the rows.

## Usage

``` r
hf_dataset_size(dataset, config = NULL, token = NULL)

hf_dataset_splits(dataset, token = NULL)

hf_dataset_parquet(dataset, config = NULL, token = NULL)

hf_dataset_croissant(dataset, token = NULL)
```

## Arguments

- dataset:

  Character string. Dataset name (e.g., "imdb", "squad").

- config:

  Optional configuration name. NULL returns all configurations.

- token:

  Character string or NULL. API token for private datasets.

## Value

\`hf_dataset_size()\` returns the viewer response including
\`size\$dataset\`, \`size\$configs\` and \`size\$splits\` when
available. \`hf_dataset_splits()\` and \`hf_dataset_parquet()\` return
tibbles with one row per split or file, respectively. Their \`partial\`,
\`pending\` and \`failed\` attributes describe viewer coverage.
\`hf_dataset_croissant()\` returns the decoded JSON-LD list.

## Examples

``` r
if (FALSE) { # \dontrun{
hf_dataset_splits("stanfordnlp/imdb")
hf_dataset_size("stanfordnlp/imdb")$size$dataset
hf_dataset_parquet("stanfordnlp/imdb", config = "plain_text")
hf_dataset_croissant("stanfordnlp/imdb")
} # }
```
