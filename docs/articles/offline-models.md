# How typical is the average model download count?

The Hub reports download counts for models. What would you expect to see
for a typical model? You can answer that question for a **2022
snapshot** with the data installed by huggingfaceR. This example needs
no network connection, token or Python installation.

## What does one row represent?

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
`models`` ``<-`` ``models_with_downloads`\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(``!`[`anyDuplicated`](https://rdrr.io/r/base/duplicated.html)`(``models``$``model``)``, ``!`[`anyNA`](https://rdrr.io/r/base/NA.html)`(``models``$``downloads``)``)`\
[`nrow`](https://rdrr.io/r/base/nrow.html)`(``models``)`\
`#> [1] 55524`

Each of the 55,524 rows describes a different model ID. Several models
may come from the same author. Download counts can include repeat
downloads and tell us little about model quality.

## Why is the average so high?

\
`counts`` ``<-`` ``models``$``downloads`\
[`mean`](https://rdrr.io/r/base/mean.html)`(``counts``)`\
`#> [1] 3588.271`\
[`median`](https://rdrr.io/r/stats/median.html)`(``counts``)`\
`#> [1] 2`\
`top_ten_share`` ``<-`` `[`sum`](https://rdrr.io/r/base/sum.html)`(`[`head`](https://rdrr.io/r/utils/head.html)`(`[`sort`](https://rdrr.io/r/base/sort.html)`(``counts``, decreasing ``=`` ``TRUE``)``, ``10``)``)`` ``/`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``counts``)`

The mean was **3,588 downloads** per model, yet half the models had **2
or fewer**. Just ten models accounted for 44.7% of recorded downloads.
Those large counts pull the mean up. Use the median to describe the
middle of this distribution.

## Which models enter a comparison by task?

\
`tagged`` ``<-`` ``!`[`is.na`](https://rdrr.io/r/base/NA.html)`(``models``$``task``)`\
[`sum`](https://rdrr.io/r/base/sum.html)`(``!``tagged``)`\
`#> [1] 18549`\
`n_text`` ``<-`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``models``$``task``[``tagged``]`` ``==`` ``"text-classification"``)`\
`share_tagged`` ``<-`` ``n_text`` ``/`` `[`sum`](https://rdrr.io/r/base/sum.html)`(``tagged``)`\
`share_all`` ``<-`` ``n_text`` ``/`` `[`nrow`](https://rdrr.io/r/base/nrow.html)`(``models``)`

18,549 models had no recorded task. The 7,935 models tagged
`text-classification` made up **21.5% of tagged models** and **14.3% of
all models** in the snapshot. Use the first share to describe the mix of
known tags. Use the second to describe how often that tag appears in the
full file. Models with missing tags may also support text
classification.

## How can I check the Hub today?

With internet access, run the following separately to inspect five
current matches. The live result uses `model_id` where the snapshot uses
`model`. A small list sorted by downloads cannot tell you how common a
task is across the Hub.

\
`current`` ``<-`` `[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``task ``=`` ``"text-classification"``, limit ``=`` ``5``)`\
`current``[`[`c`](https://rdrr.io/r/base/c.html)`(``"model_id"``, ``"task"``, ``"downloads"``)``]`

For the field definitions, open
[`?models_with_downloads`](https://farach.github.io/huggingfaceR/reference/models_with_downloads.md)
and
[`?hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md).
See also the Hub’s [guide to counting
downloads](https://huggingface.co/docs/hub/models-download-stats).
