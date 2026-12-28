# One-time release of the tested 2.5.2 archive. Manual dispatch is read-only.
mode <- commandArgs(TRUE)
stopifnot(length(mode) == 1L, mode %in% c("rehearse", "submit"))
archive <- normalizePath("huggingfaceR_2.5.2.tar.gz", mustWork = TRUE)
email <- "alexfarach@gmail.com"
info <- read.dcf("huggingfaceR/DESCRIPTION")
stopifnot(info[1, "Package"] == "huggingfaceR", info[1, "Version"] == "2.5.2",
          info[1, "Maintainer"] == paste0("Alex Farach <", email, ">"))
stopifnot(file.exists("huggingfaceR/inst/doc/offline-models.html"),
          file.exists("huggingfaceR/vignettes/offline-models.Rmd"))
log <- readLines("huggingfaceR.Rcheck/00check.log")
tests <- readLines("huggingfaceR.Rcheck/tests/testthat.Rout")
stopifnot(any(grepl("FAIL 0 | WARN 0 | SKIP 62 | PASS 1462", tests, fixed = TRUE)),
          any(grepl("checking re-building of vignette outputs.*OK", log)),
          any(grepl("checking PDF version of manual.*OK", log)),
          any(grepl("checking HTML version of manual.*OK", log)))
status <- grep("^Status:", log, value = TRUE)
if (!identical(status, "Status: OK")) {
  stop("Review R CMD check results before submitting.")
}

summary_line <- function(text) {
  message(text)
  cat(text, "\n\n", file = Sys.getenv("GITHUB_STEP_SUMMARY"), append = TRUE)
}

portal <- "https://xmpalantir.wu.ac.at/cransubmit/"
read_page <- function(url) {
  req <- httr2::req_timeout(httr2::request(url), 45)
  httr2::req_perform(req)
}

# No CRAN credentials or confirmation links are needed. Leave the email to Alex.
check_cran <- function() {
  cran <- "https://cran.r-project.org/"
  policy <- httr2::resp_body_string(read_page(paste0(cran, "web/packages/policies.html")))
  if (!grepl("Revision: 6985 ", policy, fixed = TRUE)) {
    stop("The CRAN policy has changed. Review it before submitting.")
  }
  index <- httr2::resp_body_raw(read_page(paste0(cran, "src/contrib/PACKAGES.gz")))
  # Read the unfiltered CRAN index so OS-specific reverse dependencies count.
  con <- textConnection(rawToChar(memDecompress(index, "gzip")))
  on.exit(close(con))
  db <- read.dcf(con, fields = c("Package", "Version", "Depends", "Imports", "LinkingTo",
                                "Suggests", "Enhances"))
  rownames(db) <- db[, "Package"]
  if (!"huggingfaceR" %in% rownames(db) || db["huggingfaceR", "Version"] != "2.4.0") {
    stop("CRAN no longer lists huggingfaceR 2.4.0. Review before uploading.")
  }
  reverse <- tools::package_dependencies("huggingfaceR", db, which = "all", reverse = TRUE)
  if (length(reverse[["huggingfaceR"]])) {
    stop("Check new reverse dependencies: ", paste(reverse[[1L]], collapse = ", "))
  }
  results <- read_page(paste0(cran, "web/checks/check_results_huggingfaceR.html"))
  rows <- xml2::xml_find_all(httr2::resp_body_html(results), "//table//tr[td]")
  checks <- vapply(rows, function(row) {
    cells <- trimws(xml2::xml_text(xml2::xml_find_all(row, "./td")))
    all(c("2.4.0", "OK") %in% cells)
  }, logical(1))
  if (!length(checks) || !all(checks)) stop("Review current CRAN check results.")
  message("Verified huggingfaceR 2.4.0 and ", length(checks),
          " current CRAN checks. No reverse dependencies.")
  incoming <- function(path) {
    page <- httr2::resp_body_html(read_page(paste0(cran, "incoming/", path)))
    heading <- xml2::xml_text(xml2::xml_find_first(page, "//h1"))
    if (!startsWith(heading, "Index of /incoming")) stop("Cannot verify CRAN queue.")
    links <- xml2::xml_attr(xml2::xml_find_all(page, "//a[@href]"), "href")
    if (path == "archive/") {
      links <- links[!grepl("^huggingfaceR_2[.]4[.]0[.]tar[.]gz$", links)]
    }
    if (any(grepl("^huggingfaceR_", links, ignore.case = TRUE))) {
      stop("huggingfaceR found in CRAN incoming/", path)
    }
    links
  }
  dirs <- grep("^[a-zA-Z0-9_-]+/$", incoming(""), value = TRUE)
  stopifnot(all(c("pending/", "newbies/", "pretest/") %in% dirs))
  for (path in dirs) incoming(path)
  message("No pending huggingfaceR submission in ", length(dirs), " CRAN queues.")
  page <- httr2::resp_body_html(read_page(portal))
  length(xml2::xml_find_all(page, "//form//input[@name='uploaded_file']")) == 1L
}

# devtools::submit_cran() rebuilds from a directory. Its upload helper takes
# the exact archive that passed check. Rehearse both requests before live use.
client <- devtools:::upload_cran
stopifnot(identical(devtools:::cran_submission_url, paste0(portal, "index2.php")))
comments <- readLines("cran-comments.md")
stopifnot(any(grepl("2.4.0 to 2.5.2", comments, fixed = TRUE)))
writeLines(comments, "huggingfaceR/cran-comments.md")

if (mode == "rehearse") {
  open <- check_cran()
  message("Upload form currently available: ", open)
  if (!open && Sys.getenv("MODE") == "submit") stop("CRAN is closed or the form changed.")
  calls <- 0L
  simulate <- function(req) {
    calls <<- calls + 1L
    data <- req$body$data
    stopifnot(identical(req$url, devtools:::cran_submission_url),
              identical(data$name, "Alex Farach"), identical(data$email, email))
    if (calls == 1L) {
      stopifnot(!is.null(data$uploaded_file),
                identical(data$comment, paste(comments, collapse = "\n")))
      query <- "?pkg_id=rehearsal"
    } else {
      stopifnot(calls == 2L, identical(data$pkg_id, "rehearsal"),
                identical(data$submit, "Submit package"))
      query <- "?submit=1"
    }
    httr2::response(url = paste0(portal, "index.php", query))
  }
  message("Simulating both CRAN responses. No files will be sent.")
  invisible(capture.output(
    httr2::with_mocked_responses(simulate, suppressMessages(client("huggingfaceR", archive)))
  ))
  stopifnot(calls == 2L)
  if (open && Sys.getenv("MODE") == "submit") {
    stopifnot(file.create("huggingfaceR.Rcheck/ready-to-submit"))
  }
  summary_line("R-devel checks passed. Both form requests were simulated. No upload was made in this step.")
} else {
  now <- format(Sys.time(), "%Y-%m-%d %H", tz = "America/New_York")
  stopifnot(Sys.getenv("GITHUB_REPOSITORY") == "farach/huggingfaceR",
            Sys.getenv("GITHUB_REF") == "refs/heads/main",
            Sys.getenv("GITHUB_EVENT_NAME") == "schedule",
            Sys.getenv("GITHUB_RUN_ATTEMPT") == "1",
            now >= "2027-01-08 09", now < "2027-01-09 00")
  stopifnot(file.exists("huggingfaceR.Rcheck/ready-to-submit"))
  tryCatch(
    client("huggingfaceR", archive),
    error = function(e) stop("Submission status unknown. Check email and CRAN before any further attempt.")
  )
  summary_line("CRAN acknowledged the upload. Alex must accept the email confirmation. Review is pending.")
}
