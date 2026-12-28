router_json <- function(value, status = 200L, headers = list()) {
  httr2::response(
    status_code = status, headers = c(list("Content-Type" = "application/json"), headers),
    body = charToRaw(jsonlite::toJSON(value, auto_unbox = TRUE, null = "null"))
  )
}

test_that("legacy inference parses once and checks actual HTTP status", {
  status <- 200L
  httr2::local_mocked_responses(function(req) {
    httr2::response(status_code = status, headers = list("Content-Type" = "application/json"),
      body = charToRaw(if (status == 200L) '[{"score":0.123456789,"label":"x"}]' else
                        '{"error":"unsupported token limit"}'))
  })
  out <- hf_inference("a/b", list(inputs = "x"), stop_on_error = TRUE)
  expect_s3_class(out, "data.frame")
  expect_equal(out$score, 0.123456789)
  expect_equal(hf_inference("a/b", list(), flatten = FALSE)[[1]]$label, "x")
  status <- 400L
  expect_error(hf_inference("a/b", list(), stop_on_error = TRUE), "unsupported token limit")
  expect_equal(hf_inference("a/b", list())$error, "unsupported token limit")
})

test_that("the concurrent chat template keeps session headers out of the JSON", {
  sessions <- c("bf24ffc4-2c76-4e70-9319-b2f4568e2bcf", "5b4c2345-8dfe-4950-902a-7fb2354771b6")
  bodies <- lapply(seq_len(3), function(i) {
    hf_chat_body("a/b", list(hf_user_message(as.character(i))),
                 session_id = sessions[[if (i == 3L) 2L else 1L]])
  })
  httr2::local_mocked_responses(function(req) {
    expect_null(attr(req$body$data, "session_id"))
    router_json(list(session = req$headers[["X-HF-Session-Id"]],
                     text = req$body$data$messages[[1L]]$content))
  })
  result <- hf_chat_requests(bodies, token = "fake", max_active = 2)
  expect_equal(vapply(result, .subset2, "", "session"), sessions[c(1, 1, 2)])
  expect_equal(vapply(result, .subset2, "", "text"), as.character(1:3))
})

test_that("native Responses and Messages APIs preserve fields and headers", {
  session <- "bf24ffc4-2c76-4e70-9319-b2f4568e2bcf"
  withr::local_envvar(HF_BILL_TO = "org")
  sent <- list()
  httr2::local_mocked_responses(function(req) {
    sent[[length(sent) + 1L]] <<- req
    router_json(list(id = "result", usage = list(output_tokens = 42L)))
  })
  input <- list(list(role = "developer", content = "Be brief."))
  response <- hf_responses(input, model = "a/b:fastest", reasoning = list(effort = "low"),
                           session_id = session, token = "fake", temperature = 0)
  expect_equal(response$usage$output_tokens, 42)
  expect_equal(sent[[1]]$url, "https://router.huggingface.co/v1/responses")
  expect_equal(sent[[1]]$headers[["X-HF-Session-Id"]], session)
  expect_equal(sent[[1]]$headers[["X-HF-Bill-To"]], "org")
  expect_equal(sent[[1]]$body$data, list(model = "a/b:fastest", input = input,
                                         reasoning = list(effort = "low"), temperature = 0))
  hf_messages("Hi", system = "Brief", token = "fake", endpoint_url = "https://x.test/v1/")
  expect_equal(sent[[2]]$url, "https://x.test/v1/messages")
  expect_equal(sent[[2]]$body$data$messages, list(list(role = "user", content = "Hi")))
  expect_equal(sent[[2]]$body$data$max_tokens, 1024)
  expect_error(hf_messages("Hi", max_tokens = NULL), "positive")
  expect_error(hf_responses(c("a", "b")), "unnamed")
  expect_error(hf_responses("hi", callback = identity), "callback")
  expect_error(hf_chat("hi", token = "fake", session_id = "nope"), "UUID")
  expect_length(sent, 2)
})

test_that("chat reuses session header and exposes usage only on request", {
  session <- "bf24ffc4-2c76-4e70-9319-b2f4568e2bcf"
  sent <- list()
  httr2::local_mocked_responses(function(req) {
    sent[[length(sent) + 1L]] <<- req
    router_json(list(
      choices = list(list(message = list(content = "hello"), finish_reason = "stop")),
      usage = list(completion_tokens = 3L, prompt_tokens_details = list(cached_tokens = 7L))
    ))
  })
  out <- hf_chat("x", session_id = session, details = TRUE, token = "fake",
                 stop = "END", reasoning_effort = "low")
  expect_equal(out$finish_reason, "stop")
  expect_equal(out$usage[[1]]$prompt_tokens_details$cached_tokens, 7L)
  expect_equal(sent[[1]]$body$data$stop, list("END"))
  expect_equal(sent[[1]]$body$data$reasoning_effort, "low")
  expect_null(sent[[1]]$body$data$session_id)
  conversation <- hf_conversation(session_id = session)
  for (i in 1:2) conversation <- chat(conversation, "Hi", token = "fake")
  expect_true(all(vapply(sent, function(x) {
    identical(x$headers[["X-HF-Session-Id"]], session)
  }, logical(1))))
  expect_named(hf_chat("Hi", token = "fake"),
               c("role", "content", "model", "tokens_used", "tool_calls"))
})

test_that("chat streams join text, indexed calls and usage-only events", {
  event <- function(text = NULL, tools = NULL, finish = NULL) {
    list(choices = list(list(delta = list(content = text, tool_calls = tools),
                            finish_reason = finish)))
  }
  events <- c(
    rep(list(event("a")), 300L),
    list(event(tools = list(
      list(index = 1, id = "b", `function` = list(name = "g", arguments = "{}")),
      list(index = 0, id = "a", `function` = list(name = "f", arguments = '{"x":'))
    )), event(tools = list(list(index = 0, `function` = list(arguments = "1}"))),
              finish = "tool_calls"),
    list(choices = list(), usage = list(completion_tokens = 401L)), NULL)
  )
  i <- 0L
  seen <- 0L
  result <- hf_collect_chat(function() {
    i <<- i + 1L
    events[[i]]
  }, function(x) seen <<- seen + 1L)
  out <- hf_chat_response_tibble(result, "a/b")
  expect_equal(seen, 300L)
  expect_equal(out$content, strrep("a", 300L))
  expect_equal(out$tokens_used, 401L)
  expect_equal(result$choices[[1]]$finish_reason, "tool_calls")
  calls <- out$tool_calls[[1]]
  expect_equal(calls[[1]]$id, "a")
  expect_equal(calls[[1]]$`function`$arguments, '{"x":1}')
  expect_equal(calls[[2]]$`function`$name, "g")
})

test_that("System One sends one group of named questions", {
  httr2::local_mocked_responses(function(req) {
    expect_equal(req$url, "https://router.huggingface.co/v1/systemone")
    q <- req$body$data$questions
    expect_equal(q$topic$criteria, list(food = "Meals", place = "Locations"))
    expect_equal(q$rating$criteria, list("bad", "good"))
    router_json(list(answers = list(happy = list(noul = 0.9))))
  })
  answer <- hf_decide("Wonderful!", list(
    happy = list(type = "noul", instructions = "Positive?"),
    topic = list(type = "choice", instructions = "Subject?",
                 criteria = c(food = "Meals", place = "Locations")),
    rating = list(type = "score", instructions = "Quality?", criteria = c("bad", "good"))
  ), token = "fake")
  expect_equal(answer$answers$happy$noul, 0.9)
  expect_error(hf_decide("a", list(list())), "named")
  expect_error(hf_decide("a", list(q = list(type = "choice", instructions = "?"))), "criteria")
})

test_that("router batches respect response indices and missing inputs", {
  calls <- 0L
  httr2::local_mocked_responses(function(req) {
    calls <<- calls + 1L
    expect_equal(req$url, "https://router.huggingface.co/v1/embeddings")
    expect_equal(req$body$data$model, "org/model:together")
    expect_equal(req$body$data$input, list("a", "b"))
    router_json(list(data = list(
      list(index = 1L, embedding = c(3, 4)), list(index = 0L, embedding = c(1, 2))
    )))
  })
  out <- hf_embed_batch(c("a", NA, "b"), "org/model:together", token = "fake",
                        progress = FALSE)
  expect_equal(out$embedding, list(1:2, NULL, 3:4))
  expect_equal(out$n_dims, c(2L, NA, 2L))
  expect_equal(calls, 1L)
  expect_error(hf_embed("a", dimensions = 0), "dimensions")
  expect_error(hf_embed("a", api = "task", dimensions = 7), "router")
})

test_that("base64 vectors decode and malformed batches are reported", {
  bytes <- writeBin(c(0.5, -1.25), raw(), size = 4, endian = "little")
  httr2::local_mocked_responses(function(req) {
    expect_equal(req$body$data$encoding_format, "base64")
    expect_equal(req$body$data$dimensions, 2L)
    router_json(list(data = list(list(index = 0L, embedding = jsonlite::base64_enc(bytes)))))
  })
  args <- list(encoding_format = "base64", dimensions = 2L, token = "fake")
  x <- do.call(hf_embed, c(list(text = "hi"), args))
  expect_equal(x$embedding, list(c(0.5, -1.25)))
  invalid <- do.call(hf_embed_batch, c(list(text = c("x", "y"), progress = FALSE), args))
  expect_true(all(invalid$.error))
  expect_match(invalid$.error_msg[1], "indices")
})

test_that("router speech and transcription use the expected wire formats", {
  sent <- list()
  httr2::local_mocked_responses(function(req) {
    sent[[length(sent) + 1L]] <<- req
    if (endsWith(req$url, "/audio/speech")) {
      return(httr2::response(200, headers = list("Content-Type" = "audio/mpeg"),
                             body = as.raw(1:3)))
    }
    router_json(list(text = "hi", words = list(list(word = "hi", start = 0, end = 1))))
  })
  spoken <- hf_text_to_speech(c("one", NA, "two"), token = "fake", max_active = 2L)
  expect_equal(spoken$audio, list(as.raw(1:3), NULL, as.raw(1:3)))
  expect_equal(sent[[1]]$body$data$voice, "af_heart")
  expect_equal(sent[[2]]$body$data$input, "two")
  out <- hf_transcribe(spoken$path[[1]], language = "en", return_timestamps = "word",
                       token = "fake")
  expect_equal(sent[[3]]$url, "https://router.huggingface.co/v1/audio/transcriptions")
  expect_equal(sent[[3]]$body$type, "multipart")
  expect_equal(sent[[3]]$body$data[["timestamp_granularities[]"]], "word")
  expect_equal(sent[[3]]$body$data$response_format, "verbose_json")
  expect_equal(sent[[3]]$body$data$language, "en")
  expect_equal(out$chunks[[1]][[1]]$word, "hi")
  expect_error(hf_text_to_speech(c("a", "b"), output = "same"), "distinct")
})

test_that("the word timing example requests Whisper Turbo and keeps the last interval", {
  httr2::local_mocked_responses(function(req) {
    expect_identical(req$body$data$model, "openai/whisper-large-v3-turbo")
    expect_identical(req$body$data[["timestamp_granularities[]"]], "word")
    router_json(list(text = "hello world", words = list(
      list(word = "hello", start = 0, end = 0.5),
      list(word = "world", start = 0.5, end = 1.25)
    )))
  })
  result <- hf_transcribe(as.raw(1:3), content_type = "audio/flac",
                          return_timestamps = "word", api = "router", token = "fake")
  expect_equal(result$chunks[[1]][[2]], list(word = "world", start = 0.5, end = 1.25))
})

test_that("Fal jobs poll only the router and never forward credentials to a CDN", {
  testthat::local_mocked_bindings(
    hf_fetch_provider_mapping = function(...) list(
      list(provider = "fal-ai", status = "live", task = "text-to-video",
           provider_id = "fal-ai/wan/v2"),
      list(provider = "fal-ai", status = "live", task = "image-to-image",
           provider_id = "fal-ai/flux/edit"),
      list(provider = "fal-ai", status = "live", task = "text-to-image",
           provider_id = "fal-ai/flux/schnell")
    ),
    hf_sleep = function(...) NULL
  )
  urls <- character()
  httr2::local_mocked_responses(function(req) {
    urls <<- c(urls, req$url)
    if (startsWith(req$url, "https://cdn.fal.media/")) {
      expect_null(req$headers$Authorization)
      expect_null(req$headers[["X-HF-Bill-To"]])
      return(httr2::response(200, body = as.raw(1:2)))
    }
    expect_true(startsWith(req$url, "https://router.huggingface.co/fal-ai/"))
    if (grepl("schnell", req$url)) {
      expect_equal(req$body$data$image_size, list(width = 512, height = 768))
      return(router_json(list(images = list(list(url = "https://cdn.fal.media/img.jpg")))))
    }
    expect_match(req$url, "_subdomain=queue")
    if (grepl("/status", req$url)) return(router_json(list(status = "COMPLETED")))
    if (grepl("/requests/", req$url)) {
      return(router_json(list(video = list(url = "https://cdn.fal.media/video.mp4"),
                              images = list(list(url = "https://cdn.fal.media/img.jpg")))))
    }
    if (grepl("/edit", req$url)) {
      expect_match(req$body$data$image_url, "^data:image/png;base64,")
      expect_equal(req$body$data$image_urls, list(req$body$data$image_url))
    }
    router_json(list(status = "IN_QUEUE", request_id = "id",
                     response_url = "https://queue.fal.run/fal-ai/wan/requests/id"))
  })
  video <- hf_text_to_video("waves", token = "fake")
  expect_equal(video$video[[1]], as.raw(1:2))
  expect_length(urls, 4)
  image <- hf_text_to_image("lake", model = "a/b:fal-ai", width = 512, height = 768,
                            token = "fake")
  expect_equal(image$image[[1]], as.raw(1:2))
  edited <- hf_image_to_image(as.raw(1:100), "blue sky", token = "fake")
  expect_equal(edited$image[[1]], as.raw(1:2))
  expect_error(hf_fal_poll(list(status = "FAILED", request_id = "id",
    response_url = "https://queue.fal.run/fal-ai/wan/requests/id"), "fake"), "FAILED")
})

test_that("media tasks use raw uploads or base64 with parameters", {
  httr2::local_mocked_responses(function(req) {
    if (identical(req$body$type, "raw")) {
      expect_equal(req$body$data, as.raw(1:3))
      return(router_json(list(list(label = "cat", score = 0.9))))
    }
    expect_identical(openssl::base64_decode(req$body$data$inputs), as.raw(1:4))
    expect_equal(req$body$data$parameters$subtask, "semantic")
    router_json(list(list(label = "water", score = 0.7, mask = "AQI=")))
  })
  out <- hf_segment_image(list(as.raw(1:4), NA_character_), subtask = "semantic",
                          endpoint_url = "https://test.example")
  expect_equal(out$mask, list(as.raw(1:2), NULL))
  expect_equal(out$label, c("water", NA))
  sound <- hf_classify_audio(as.raw(1:3), model = "a/b", endpoint_url = "https://test.example")
  expect_equal(sound$label, "cat")
  expect_error(hf_segment_image("x", subtask = "invalid"), "subtask|arg")
})
