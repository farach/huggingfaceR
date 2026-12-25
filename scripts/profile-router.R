# Rscript scripts/profile-router.R <installed library> [reference.rds]
# Run once per version, with the same reference file. No network or HF token.
args <- commandArgs(trailingOnly = TRUE)
.libPaths(c(args[[1]], .libPaths()))
hf <- loadNamespace("huggingfaceR", lib.loc = args[[1]])
options(httr2_mock = function(req) stop("Unexpected network request"))
texts <- sprintf("sentence %d", 1:1000)
records <- rep(list(list(id = "a/b", likes = 8L, tags = list("x", "y"))), 10000)
scenarios <- list(
  chat_bodies = function() lapply(texts, function(x) {
    hf$hf_chat_body("a/b", list(list(role = "user", content = x)), 100L, 0.2,
                    top_p = 0.8, tools = NULL)
  }),
  task_requests = function() {
    requests <- hf$hf_build_batch_requests("a/b:hf-inference", texts,
                                            list(top_k = 3L), token = "mock")
    lapply(requests, function(x) x$body$data)
  },
  hub_records = function() hf$hf_bind_records(records, function(x) {
    list(id = x$id, likes = x$likes, tags = list(unlist(x$tags)))
  })
)

reference <- lapply(scenarios, function(f) f())
if (length(args) > 1L) {
  if (file.exists(args[[2]])) {
    stopifnot(identical(reference, readRDS(args[[2]])))
  } else {
    saveRDS(reference, args[[2]])
  }
}
for (name in names(scenarios)) {
  f <- scenarios[[name]]
  invisible(gc())
  times <- replicate(9, {
    start <- as.numeric(Sys.time())
    invisible(f())
    as.numeric(Sys.time()) - start
  })
  cat(sprintf("%s median %.1f ms\n", name, 1000 * median(times)))
}

# The versioned router format is new. Compare both parsers against known
# vectors, with records delivered out of order.
if (exists("hf_router_vectors", hf, inherits = FALSE) &&
    requireNamespace("RcppSimdJson", quietly = TRUE)) {
  n <- 100L
  payload <- lapply(rev(seq_len(n)), function(i) {
    list(index = i - 1L, embedding = round(sin(seq_len(384L) + i), 6))
  })
  bytes <- charToRaw(jsonlite::toJSON(list(data = payload), auto_unbox = TRUE, digits = NA))
  decode <- function(fast) {
    options(huggingfaceR.simdjson = fast)
    resp <- httr2::response(200L, headers = list("Content-Type" = "application/json"),
                            body = bytes)
    hf$hf_router_vectors(resp, n)
  }
  expected <- lapply(rev(payload), `[[`, "embedding")
  for (fast in c(FALSE, TRUE)) {
    stopifnot(isTRUE(all.equal(decode(fast), expected, tolerance = 1e-12)))
    times <- replicate(5L, {
      start <- as.numeric(Sys.time())
      invisible(decode(fast))
      as.numeric(Sys.time()) - start
    })
    cat(if (fast) "simdjson" else "jsonlite", median(times) * 1000, "ms\n")
  }
}
