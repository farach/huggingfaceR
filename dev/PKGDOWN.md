# Stable and development documentation

The root site is the accepted CRAN release. `/dev/` follows `main`,
including three-component release candidates. The development build sets
pkgdown’s `development.mode` to `devel` in its staging copy to keep
those builds under `/dev/`. The release tag and CRAN checks still
protect the root. Newly built sites include a Versions menu, version
notice, and installation instructions. pkgdown marks development pages
`noindex`.

The dedicated `pkgdown.yaml` workflow stages both trees on `gh-pages`,
then uploads the combined branch with `actions/upload-pages-artifact`
and publishes with `actions/deploy-pages` when Pages is configured for
GitHub Actions. Development publishing cleans only `gh-pages:dev/`.
Stable publishing cleans the root but excludes `/dev/`. The workflow
concurrency group uses `queue: max`: one run executes at a time and up
to 100 pending runs wait without replacing one another. Runs beyond that
queue capacity are canceled.

The build job has read-only repository permissions and neither checkout
persists credentials. Pull requests produce build artifacts only. A
separate publish job consumes those artifacts with write permissions and
never runs for pull requests.

## Automatic publication after CRAN acceptance

GitHub Pages uses GitHub Actions. Every six hours, at 02:23, 08:23,
14:23 and 20:23 UTC, the pkgdown workflow on main checks the CRAN source
index and the live homepage. The first check after a new version appears
on CRAN selects its published GitHub release. No deployment runs when
the live version already matches.

The release must have the exact tag `vX.Y.Z`. If a CRAN submission
workflow exists for that version, its pinned SHA-256 must match the
release source archive. A missing release, a conflicting archive or an
unreadable site stops publication. Resolve the mismatch before the next
check. The workflow never selects a version older than the live site.

Run **pkgdown** on **main** with **target** set to **check** to see the
decision without publishing. GitHub can delay scheduled checks or
disable them after 60 days of inactivity in a public repository. See
[scheduled workflow
behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
The check leaves CRAN submissions, tags, Pages settings and branch
protection unchanged. Deployments for the scheduled check run from main,
which the GitHub Pages environment allows.

## Stable releases: publish committed docs, never rebuild in CI

Maintainers build release documentation locally. Run the offline
examples and verify the public case studies against their pinned inputs.
Keep paid inference and private account operations out of published
renders. Check the three-component release version, reference index,
rendered article outputs, and figure assets, then commit the complete
executed `docs/` tree **before tagging the release**. Keep
development-only APIs out of that release source and documentation.
Normalize generated text files to LF on Windows before committing.

A published, non-draft, non-prerelease GitHub release triggers stable
staging. The workflow checks out `refs/tags/vX.Y.Z`, requires that tag
to match DESCRIPTION, and verifies both DESCRIPTION and the committed
documentation navbar version against the current CRAN source index. It
copies the tag’s committed `docs/` verbatim and verifies file names and
hashes. It never renders stable articles in CI. Existing executed output
and images are preserved. Any tag-level `docs/dev/` tree is excluded;
the published sibling dev tree remains untouched.

If a GitHub release is newer than CRAN, the release job checks the tag,
DESCRIPTION and documentation versions, records the deferral and skips
publication. A premature manual stable dispatch still fails. After
acceptance, the scheduled run publishes automatically. For manual
recovery, run the workflow on **main** with **target** set to **stable**
and **tag** set to the exact accepted tag. Old tags cannot roll the root
back to an older CRAN version. Older tags that lack the workflow can
also be staged through a main dispatch, provided their committed docs
pass the same checks.

Main pushes and manual dev runs build main under `/dev/` for both
release candidates and development versions. Manual dispatches must
select main as the workflow branch. Before Actions deployment, the
combined root is checked against CRAN again. If CRAN advances, stage the
new release’s committed stable docs before publishing dev. No package
release, tag, merge, or Pages configuration change is performed by this
workflow.

## Local checks

Run `python3 -B .github/test_cran_site.py` for the offline scheduling
tests. Run `python3 -B .github/cran_site.py` to check the public site
and CRAN. The live check uses GitHub CLI when an update is due.

Run `Rscript -e 'source("scripts/test-pkgdown.R")'` for offline guards,
including nonexistent stable destinations, execution from
release-version checkouts, and verbatim stable asset copying. CI runs
the same guards on Linux.

For a disposable dev build, source `scripts/pkgdown.R`, call
`pkgdown_prepare()` with a source copy and scratch destination, then
`pkgdown::build_site_github_pages(pkg, examples = FALSE, install = TRUE)`
and `pkgdown_check_site(pkg, "dev")`. Never build over the committed
stable `docs/`. For stable staging, call `pkgdown_stage_stable()` with
the release source copy, a nonexistent destination, the exact tag, and
the verified CRAN version.

For offline dev builds, clear `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN`,
and set `HF_RUN_LOCAL_EXAMPLES` and `HF_CASE_STUDY_RUN_*` flags to false
in the build process. Reference `examples = FALSE` does not disable
vignette evaluation. CI has no HF token secret. The hosted examples show
code readers can run separately. The offline walkthrough and constructed
vector example render in both editions. The case studies include
verified summaries and code to reproduce them without account
credentials.

References: [pkgdown development
mode](https://pkgdown.r-lib.org/reference/build_site.html#development-mode),
[r-lib/actions pkgdown
template](https://github.com/r-lib/actions/blob/v2/examples/pkgdown.yaml),
[concurrency
queues](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency),
and [Pages publishing
sources](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
