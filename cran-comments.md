## Submission type

This update of huggingfaceR from 2.4.0 to 2.5.3 adds tools to manage
dedicated Hugging Face Inference Endpoints and expands support for
inference providers, chat, media tasks and dataset access. Batch
classification now preserves input order when reviews are missing.
This release also updates the speech transcription model, accepts
empty or plain text replies to Hub deletion requests and supports
both names of the text argument in Sentence Transformers.
The package imports curl and openssl for HTTP and upload operations.

## Checks

The maintainer scheduled this submission through GitHub Actions. The
workflow checks this source archive with R-devel on Linux using
R CMD check --as-cran, including the PDF and HTML manuals. It stops
before uploading if the check reports any errors, warnings or notes.

The same source revision passed R CMD check --as-cran --no-manual
on Linux with R-devel, R-release and R-oldrel-1, and on Windows and
macOS with R-release. See the results at
https://github.com/farach/huggingfaceR/actions/runs/52206842890.

The CRAN index lists no reverse dependencies.

## Network use and optional software

The CRAN test run skips 62 tests that require a non-CRAN environment,
including live service calls and local model checks. No account token
or paid inference is needed to check the package. Examples that require
credentials, Python software or model downloads are marked as dontrun.
Remote changes to dedicated endpoints require explicit confirmation.
The package includes no model weights or third-party Python source.

The six Hub listing helpers now query the public API from R without
Python. The optional task-specific model loader passes the model ID
and token directly to Transformers. Separate integration tests cover
public Hub queries, local predictions and model loading with Python.

The source includes one offline vignette using bundled model metadata.
It runs without an account, network connection or Python installation.
Twelve additional articles are available on the package website.
