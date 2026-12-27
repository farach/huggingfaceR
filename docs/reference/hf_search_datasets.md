# Search Datasets on Hugging Face Hub

Search for datasets using various filters.

## Usage

``` r
hf_search_datasets(
  search = NULL,
  task = NULL,
  language = NULL,
  size = NULL,
  sort = "downloads",
  limit = 30,
  token = NULL,
  author = NULL,
  gated = NULL,
  tags = NULL,
  benchmark = NULL,
  expand = NULL
)
```

## Arguments

- search:

  Character string. Search query to filter datasets.

- task:

  Character string. Filter by task.

- language:

  Character string. Filter by language.

- size:

  Hub size category, for example \`"1K\<n\<10K"\`.

- sort:

  Sort by "downloads", "likes", "created", "updated" or
  "trending_score". Default: "downloads".

- limit:

  Integer. Maximum number of datasets to return. Default: 30.

- token:

  Character string or NULL. API token for authentication.

- author:

  Dataset owner.

- gated:

  Optional logical. Filter to gated or ungated repositories.

- tags:

  Additional Hub filters.

- benchmark:

  Optional benchmark name.

- expand:

  Optional vector of Hub fields such as \`"trendingScore"\` or
  \`"inferenceProviderMapping"\`. Returns the selected API fields with
  their native names and \`id\` instead of the standard summary columns.

## Value

A tibble with dataset information.

## Examples

``` r
if (FALSE) { # \dontrun{
# Search datasets
hf_search_datasets(search = "sentiment", limit = 10)
} # }
```
