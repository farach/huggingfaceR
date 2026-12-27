# Auditing Claude Usage in the Anthropic Economic Index

## Which kinds of requests were most common?

In the **May 2026 global sample** of Claude.ai use, the largest broad
request category was content creation and copywriting (22.72%). The
[Anthropic Economic
Index](https://huggingface.co/datasets/Anthropic/EconomicIndex) also
reports narrower categories. Ranking both levels together would compare
a broad group like Education & Learning with Homework, which sits at a
finer level.

| Broad request category         | Published share |
|:-------------------------------|----------------:|
| Content Creation & Copywriting |          22.72% |
| Education & Learning           |          13.23% |
| Software Development           |          11.51% |

These are the three highest reported shares among 20 level-2 request
categories. They describe sampled Claude.ai usage. They cannot tell us
the share of workers using AI or how much work AI replaced.

## Reproduce the comparison

The June 26 release contains two monthly windows. Pin the repository
revision and file so later releases cannot silently change the answer.
This public download is about 219 MB. It requires no token. Run the code
in order or set `HF_CASE_STUDY_RUN_PUBLIC_DATA=true` when rendering.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
[`options`](https://rdrr.io/r/base/options.html)`(``timeout ``=`` `[`max`](https://rdrr.io/r/base/Extremes.html)`(``300``, `[`getOption`](https://rdrr.io/r/base/options.html)`(``"timeout"``)``)``)`\
`path`` ``<-`` `[`hf_hub_download`](https://farach.github.io/huggingfaceR/reference/hf_hub_download.md)`(`\
`  ``"Anthropic/EconomicIndex"``,`\
`  ``"release_2026_06_26/data/aei_claude_ai_2026-06-26.csv"``,`\
`  repo_type ``=`` ``"dataset"``,`\
`  revision ``=`` ``"f2c8dc763ffb71835f6d1a05b76cd4e67351c2a9"`\
`)`\
`aei`` ``<-`` `[`read.csv`](https://rdrr.io/r/utils/read.table.html)`(``path``, colClasses ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``geo_id ``=`` ``"character"``,`\
`                                    node_external_id ``=`` ``"character"``)``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``aei``)`` ``==`` ``1636573``, `[`ncol`](https://rdrr.io/r/base/nrow.html)`(``aei``)`` ``==`` ``10``)`\
[`count`](https://dplyr.tidyverse.org/reference/count.html)`(``aei``, ``date_start``, ``date_end``)`

The 1,636,573 rows are **aggregate measurements**. A single window
contains many metrics at global, country and subregion levels. Counting
those rows would give the number of measurements, not the number of
users.

\
`may`` ``<-`` ``aei`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``date_start`` ``==`` ``"2026-05-01"``, ``date_end`` ``==`` ``"2026-06-01"``,`\
`         ``geo_id`` ``==`` ``"GLOBAL"``, ``geo_level`` ``==`` ``"global"``)`\
\
`requests`` ``<-`` ``may`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``category_name`` ``==`` ``"request"``, ``metric_id`` ``==`` ``"pct"``,`\
`         ``hierarchy_level`` ``==`` ``2``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``node_name``, ``value``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(`[`desc`](https://dplyr.tidyverse.org/reference/desc.html)`(``value``)``)`\
\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``requests``)`` ``==`` ``20``, ``!`[`anyDuplicated`](https://rdrr.io/r/base/duplicated.html)`(``requests``$``node_name``)``,`\
`          `[`identical`](https://rdrr.io/r/base/identical.html)`(`[`head`](https://rdrr.io/r/utils/head.html)`(``requests``$``node_name``, ``3``)``,`\
`                    `[`c`](https://rdrr.io/r/base/c.html)`(``"Content Creation & Copywriting"``, ``"Education & Learning"``,`\
`                      ``"Software Development"``)``)``,`\
`          `[`identical`](https://rdrr.io/r/base/identical.html)`(`[`head`](https://rdrr.io/r/utils/head.html)`(``requests``$``value``, ``3``)``, `[`c`](https://rdrr.io/r/base/c.html)`(``22.72``, ``13.23``, ``11.51``)``)``)`\
[`head`](https://rdrr.io/r/utils/head.html)`(``requests``, ``3``)`

The source already reports `pct` on a 0 to 100 scale. Keep the published
values. Renormalizing only the top three would answer a different
question.

## How does this differ from the share of work use?

The `overall` category measures several things. The work-use share was
**43.36%**. The mean AI autonomy score was **2.74** in the source’s
score units. Only the work-use measure here takes a percent sign.

\
`overall`` ``<-`` ``may`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``category_name`` ``==`` ``"overall"``, ``hierarchy_level`` ``==`` ``0``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``metric_id``, ``value``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!`[`anyDuplicated`](https://rdrr.io/r/base/duplicated.html)`(``overall``$``metric_id``)``)`\
`values`` ``<-`` `[`setNames`](https://rdrr.io/r/stats/setNames.html)`(``overall``$``value``, ``overall``$``metric_id``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``values``[[``"use_case_work_pct"``]``]`` ``==`` ``43.36``,`\
`          ``values``[[``"ai_autonomy_mean"``]``]`` ``==`` ``2.74``)`\
`values``[`[`c`](https://rdrr.io/r/base/c.html)`(``"use_case_work_pct"``, ``"ai_autonomy_mean"``)``]`

## What if I need an occupational task?

Use the O\*NET task rows separately. Keep the same geography and month,
then select level 0 within the O\*NET hierarchy. These rows describe
mappings of sampled use to tasks. They cannot establish which workers
used Claude or which occupations experienced changes in employment.

\
`tasks`` ``<-`` ``may`` ``|>`\
`  `[`filter`](https://dplyr.tidyverse.org/reference/filter.html)`(``category_name`` ``==`` ``"onet"``, ``metric_id`` ``==`` ``"pct"``, ``hierarchy_level`` ``==`` ``0``)`` ``|>`\
`  `[`select`](https://dplyr.tidyverse.org/reference/select.html)`(``node_external_id``, ``node_name``, ``value``)`` ``|>`\
`  `[`arrange`](https://dplyr.tidyverse.org/reference/arrange.html)`(`[`desc`](https://dplyr.tidyverse.org/reference/desc.html)`(``value``)``)`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`nrow`](https://rdrr.io/r/base/nrow.html)`(``tasks``)`` ``==`` ``2713``)`\
[`head`](https://rdrr.io/r/utils/head.html)`(``tasks``, ``3``)`

When changing the release, check its date boundaries and hierarchy
definitions before updating the expected values.
