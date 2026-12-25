commit_json <- function(value) {
  httr2::response(200L, headers = list("Content-Type" = "application/json"),
                  body = charToRaw(jsonlite::toJSON(value, auto_unbox = TRUE)))
}

test_that("regular uploads check paths, sample and commit on the selected branch", {
  path <- tempfile()
  contents <- rep(as.raw(1:8), 80)
  writeBin(contents, path)
  calls <- character()
  httr2::local_mocked_responses(function(req) {
    calls <<- c(calls, req$url)
    expect_match(req$url, "feature%2Fdata$", perl = TRUE)
    if (grepl("paths-info", req$url)) {
      expect_equal(req$body$data$paths, list("data/file"))
      return(commit_json(list()))
    }
    if (grepl("preupload", req$url)) {
      file <- req$body$data$files[[1L]]
      expect_equal(file$size, length(contents))
      expect_identical(openssl::base64_decode(file$sample), contents[1:512])
      return(commit_json(list(files = list(list(path = "data/file", uploadMode = "regular")))))
    }
    expect_equal(req$body$content_type, "application/x-ndjson")
    lines <- strsplit(rawToChar(req$body$data), "\n")[[1L]]
    expect_equal(jsonlite::parse_json(lines[1])$value$summary, "Upload data/file")
    expect_identical(openssl::base64_decode(jsonlite::parse_json(lines[2])$value$content), contents)
    commit_json(list(commitOid = "abc"))
  })
  out <- hf_upload_file(path, "org/repo", "data/file", revision = "feature/data",
                        token = "fake", confirm = TRUE)
  expect_equal(out$commitOid, "abc")
  expect_length(calls, 3L)
})

test_that("overwriting and invalid paths are guarded before uploading any file bytes", {
  path <- tempfile()
  writeBin(as.raw(1:2), path)
  httr2::local_mocked_responses(function(req) {
    expect_match(req$url, "/paths-info/main")
    commit_json(list(list(path = "data")))
  })
  expect_error(hf_upload_file(path, "a/b", "data", token = "fake", confirm = TRUE),
               "already exists")
  expect_error(hf_upload_file(path, "a/b", "../file", token = "fake", confirm = TRUE),
               "relative")
})

test_that("basic LFS uploads stream from disk without forwarding the bearer token", {
  path <- tempfile()
  writeBin(charToRaw("test data"), path)
  oid <- unclass(as.character(openssl::sha256(charToRaw("test data"))))
  sent <- FALSE
  httr2::local_mocked_responses(function(req) {
    if (grepl("preupload", req$url)) {
      return(commit_json(list(files = list(list(path = "data", uploadMode = "lfs")))))
    }
    if (endsWith(req$url, "/objects/batch")) {
      expect_equal(req$body$data$objects[[1]]$oid, oid)
      action <- list(upload = list(href = "https://storage.example/data"))
      return(commit_json(list(objects = list(list(oid = oid, actions = action)))))
    }
    if (startsWith(req$url, "https://storage.example")) {
      sent <<- TRUE
      expect_null(req$headers$Authorization)
      expect_equal(req$method, "PUT")
      expect_equal(req$body$data, path)
      return(httr2::response(200))
    }
    expect_true(sent)
    expect_match(rawToChar(req$body$data), "lfsFile")
    commit_json(list(commitOid = "ok"))
  })
  expect_equal(hf_upload_file(path, "a/b", "data", token = "fake", confirm = TRUE,
                              overwrite = TRUE)$commitOid, "ok")
})
