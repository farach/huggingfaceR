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

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
`path`` ``<-`` `[`hf_hub_download`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md)`(`\
`  ``"openai/gdpval"``, ``"data/train-00000-of-00001.parquet"``,`\
`  repo_type ``=`` ``"dataset"``,`\
`  revision ``=`` ``"11e7900cdcac61bc4daf59e65feb238acda98fbf"`\
`)`\
`tasks`` ``<-`` ``arrow``::`[`read_parquet`](https://arrow.apache.org/docs/r/reference/read_parquet.html)`(``path``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``tasks``)`` ``==`` ``220``, `[`ncol`](https://rdrr.io/r/base/nrow.html)`(``tasks``)`` ``==`` ``12``,`\
`          ``!`[`anyNA`](https://rdrr.io/r/base/NA.html)`(``tasks``$``task_id``)``, ``!`[`anyDuplicated`](https://rdrr.io/r/base/duplicated.html)`(``tasks``$``task_id``)``,`\
`          ``!`[`anyNA`](https://rdrr.io/r/base/NA.html)`(``tasks``$``sector``)``, `[`n_distinct`](https://dplyr.tidyverse.org/reference/n_distinct.html)`(``tasks``$``sector``)`` ``==`` ``9``,`\
`          ``!`[`anyNA`](https://rdrr.io/r/base/NA.html)`(``tasks``$``occupation``)``, `[`n_distinct`](https://dplyr.tidyverse.org/reference/n_distinct.html)`(``tasks``$``occupation``)`` ``==`` ``44``,`\
`          `[`all`](https://rdrr.io/r/base/all.html)`(`[`table`](https://rdrr.io/r/base/table.html)`(``tasks``$``occupation``)`` ``==`` ``5``)``)`

There are five tasks per occupation across 44 occupations and nine
sectors. Each occupation therefore has the same weight in an unweighted
average over these tasks. This design gives no information about the
employment share of each occupation.

## Count tasks with files

[`lengths()`](https://rdrr.io/r/base/lengths.html) counts the entries
inside each row’s list. Counting nonmissing columns would miss the
difference between an empty list and a list of files.

\
`n_ref`` ``<-`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``reference_files``)`\
`n_out`` ``<-`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``deliverable_files``)`\
`present`` ``<-`` ``function``(``x``)`` ``!`[`is.na`](https://rdrr.io/r/base/NA.html)`(``x``)`` ``&`` `[`nzchar`](https://rdrr.io/r/base/nchar.html)`(`[`trimws`](https://rdrr.io/r/base/trimws.html)`(``x``)``)`\
`rubrics`` ``<-`` ``present``(``tasks``$``rubric_pretty``)`` ``&`` ``present``(``tasks``$``rubric_json``)`\
\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`all`](https://rdrr.io/r/base/all.html)`(``n_ref`` ``==`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``reference_file_urls``)``)``,`\
`          `[`all`](https://rdrr.io/r/base/all.html)`(``n_ref`` ``==`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``reference_file_hf_uris``)``)``,`\
`          `[`all`](https://rdrr.io/r/base/all.html)`(``n_out`` ``==`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``deliverable_file_urls``)``)``,`\
`          `[`all`](https://rdrr.io/r/base/all.html)`(``n_out`` ``==`` `[`lengths`](https://rdrr.io/r/base/lengths.html)`(``tasks``$``deliverable_file_hf_uris``)``)``,`\
`          `[`sum`](https://rdrr.io/r/base/sum.html)`(``n_ref`` ``>`` ``0``)`` ``==`` ``125``, `[`max`](https://rdrr.io/r/base/Extremes.html)`(``n_ref``)`` ``==`` ``17``,`\
`          `[`sum`](https://rdrr.io/r/base/sum.html)`(``n_out`` ``>`` ``0``)`` ``==`` ``185``, `[`all`](https://rdrr.io/r/base/all.html)`(``rubrics``)``)`\
[`c`](https://rdrr.io/r/base/c.html)`(``references ``=`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``n_ref`` ``>`` ``0``)``, deliverables ``=`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``n_out`` ``>`` ``0``)``,`\
`  both_rubrics ``=`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``rubrics``)``)`\
[`round`](https://rdrr.io/r/base/Round.html)`(``100`` ``*`` `[`mean`](https://rdrr.io/r/base/mean.html)`(``n_ref`` ``>`` ``0``)``, ``1``)`

Matching list lengths are a first check. They cannot verify that each
URL points to the right file or that the file can be opened. Before
running a full evaluation, inspect tasks with several references and
check the files against their instructions.

\
`tasks`` ``|>`\
`  `[`transmute`](https://dplyr.tidyverse.org/reference/transmute.html)`(``task_id``, ``occupation``, references ``=`` ``n_ref``, deliverables ``=`` ``n_out``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(`[`desc`](https://dplyr.tidyverse.org/reference/desc.html)`(``references``)``)`` ``|>`\
`  `[`head`](https://rdrr.io/r/utils/head.html)`(``3``)`

## What can a Hub search tell us?

The pinned dataset above is reproducible. A live search can change as
repositories change. Use it to find candidates for further reading.

\
`matches`` ``<-`` `[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``search ``=`` ``"gdpval"``, limit ``=`` ``10``)`\
`matches`

A search hit alone cannot establish that a model was evaluated. Before
comparing scores, look for a documented model revision, the tasks and
files supplied, and the scoring procedure.
