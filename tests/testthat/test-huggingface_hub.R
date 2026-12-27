test_that("hf_list_datasets matches tag labels and returns original Hub IDs", {
  local_mocked_bindings(hf_hub_get_json = function(url) {
    list(dataset = list(
      list(id = "dataset:Org/Film-Reviews.v1", label = "Org/Film-Reviews.v1"),
      list(id = "dataset:other/emotion", label = "other/emotion")
    ))
  })

  ids <- c("dataset:Org/Film-Reviews.v1", "dataset:other/emotion")
  expect_identical(hf_list_datasets(), ids)
  expect_identical(hf_list_datasets("^org/film-reviews_v1$"), ids[1])
  expect_identical(hf_list_datasets("absent"), character())
})

test_that("model tag lists match names and return filter IDs without Python", {
  local_mocked_bindings(hf_hub_get_json = function(url) {
    list(
      library = list(list(id = "tf", label = "TensorFlow")),
      language = list(list(id = "en", label = "English")),
      license = list(list(id = "license:mit", label = "MIT"))
    )
  })
  expect_identical(hf_list_libraries("pytorch|tensorflow"), "tf")
  expect_identical(hf_list_languages("^en$"), "en")
  expect_identical(hf_list_licenses("^mit$"), "license:mit")
})

test_that("hf_list_datasets returns a character vector of matching IMDb tags", {
  skip_on_cran()
  skip_if_hub_unreachable()

  imdb_datasets <- hf_list_datasets("imdb")
  expect_type(imdb_datasets, "character")
  expect_gt(length(imdb_datasets), 0)
  expect_match(imdb_datasets, "^dataset:.*imdb", ignore.case = TRUE)
})

test_that("hf_list_datasets returns multiple matching tags for emo", {
  skip_on_cran()
  skip_if_hub_unreachable()

  emo_datasets <- hf_list_datasets("emo")
  expect_gt(length(emo_datasets), 1)
  expect_match(emo_datasets, "^dataset:.*emo", ignore.case = TRUE)
})
