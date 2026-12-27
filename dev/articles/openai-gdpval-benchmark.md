# Auditing the OpenAI GDPval Benchmark

## How many tasks need supporting files?

**125 of 220 tasks (56.8%)** in this public
[GDPval](https://huggingface.co/datasets/openai/gdpval) file list at
least one reference. A pipeline that reads only prompts would skip
listed inputs on more than half the tasks. The largest reference list
has 17 files.

| What is listed in each task? | Tasks with an entry | Tasks without one |
|:-----------------------------|--------------------:|------------------:|
| Reference files              |                 125 |                95 |
| Deliverable files            |                 185 |                35 |
| Both rubric formats          |                 220 |                 0 |

Each row uses the same 220 tasks. A single task can appear in multiple
rows. An empty file list alone says nothing about whether an answer is
required, how difficult the task is or how well a model performed.

## Read the public sample

Run these steps in order with `arrow` installed. Only the small Parquet
file is downloaded. The example sends no prompts to a model. Set
`HF_CASE_STUDY_RUN_PUBLIC_DATA=true` to run the checks during rendering.

``` r

library(huggingfaceR)
library(dplyr)
path <- hf_hub_download(
  "openai/gdpval", "data/train-00000-of-00001.parquet",
  repo_type = "dataset",
  revision = "11e7900cdcac61bc4daf59e65feb238acda98fbf"
)
tasks <- arrow::read_parquet(path)
stopifnot(nrow(tasks) == 220, ncol(tasks) == 12,
          !anyNA(tasks$task_id), !anyDuplicated(tasks$task_id),
          !anyNA(tasks$sector), n_distinct(tasks$sector) == 9,
          !anyNA(tasks$occupation), n_distinct(tasks$occupation) == 44,
          all(table(tasks$occupation) == 5))
```

There are five tasks per occupation across 44 occupations and nine
sectors. Each occupation therefore has the same weight in an unweighted
average over these tasks. This design gives no information about the
employment share of each occupation.

## Count tasks with files

[`lengths()`](https://rdrr.io/r/base/lengths.html) counts the entries
inside each row’s list. Counting nonmissing columns would miss the
difference between an empty list and a list of files.

``` r

n_ref <- lengths(tasks$reference_files)
n_out <- lengths(tasks$deliverable_files)
present <- function(x) !is.na(x) & nzchar(trimws(x))
rubrics <- present(tasks$rubric_pretty) & present(tasks$rubric_json)

stopifnot(all(n_ref == lengths(tasks$reference_file_urls)),
          all(n_ref == lengths(tasks$reference_file_hf_uris)),
          all(n_out == lengths(tasks$deliverable_file_urls)),
          all(n_out == lengths(tasks$deliverable_file_hf_uris)),
          sum(n_ref > 0) == 125, max(n_ref) == 17,
          sum(n_out > 0) == 185, all(rubrics))
c(references = sum(n_ref > 0), deliverables = sum(n_out > 0),
  both_rubrics = sum(rubrics))
round(100 * mean(n_ref > 0), 1)
```

Matching list lengths are a first check. They cannot verify that each
URL points to the right file or that the file can be opened. Before
running a full evaluation, inspect tasks with several references and
check the files against their instructions.

``` r

tasks |>
  transmute(task_id, occupation, references = n_ref, deliverables = n_out) |>
  arrange(desc(references)) |>
  head(3)
```

## What can a Hub search tell us?

The pinned dataset above is reproducible. A live search can change as
repositories change. Use it to find candidates for further reading.

``` r

matches <- hf_search_models(search = "gdpval", limit = 10)
matches
```

A search hit alone cannot establish that a model was evaluated. Before
comparing scores, look for a documented model revision, the tasks and
files supplied, and the scoring procedure.
