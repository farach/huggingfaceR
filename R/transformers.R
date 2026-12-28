
hf_pipeline <- function(model_id, tokenizer = NULL, task = NULL, ...) {
  hf_import_pipeline()

  if (is.null(tokenizer)) tokenizer <- reticulate::py$AutoTokenizer$from_pretrained(model_id)

  reticulate::py$pipeline(task = task, model = model_id, tokenizer = tokenizer, ...)
}


#' Load a pipeline object from Hugging Face - pipelines usually include a model, tokenizer and task.
#'
#' Load Model from Hugging Face
#'
#' @param model_id The id of the model given in the url by https://huggingface.co/model_name.
#' @param tokenizer The tokenizer function used to tokenize inputs. Defaults to NULL (one will be automatically loaded).
#' @param task The task the model will accomplish. Run hf_list_tasks() for options.
#' @param ... Fed to the hf_pipeline function
#'
#' @returns A Hugging Face model ready for prediction.
#' @examples
#' \dontrun{
#' pipe <- hf_load_pipeline("distilbert-base-uncased-finetuned-sst-2-english",
#'                          task = "sentiment-analysis")
#' pipe("I love R.")
#' }
#' @export
#' @seealso
#' \url{https://huggingface.co/docs/transformers/main/en/pipeline_tutorial}
hf_load_pipeline <- function(model_id,
                          tokenizer = NULL,
                          task = NULL, ...) {
  if (is.null(tokenizer)) tokenizer <- hf_load_tokenizer(model_id)

  pipeline <-
    hf_pipeline(model_id, tokenizer = tokenizer, task = task, ...)

  message(glue::glue("\n\n{model_id} is ready for {pipeline$task}", .trim = FALSE))

  return(pipeline)
}


#' Load an AutoTokenizer from a pre-tained model
#'
#' Load Tokenizer for Hugging Face Model
#'
#' @param model_id The id of the model given in the url by https://huggingface.co/model_name.
#' @param ... sent to the `AutoTokenizer.from_pretained()`, accepts named arguments e.g. use_fast \url{https://huggingface.co/docs/transformers/main_classes/tokenizer}
#'
#' @returns A Hugging Face model's tokenizer.
#' @examples
#' \dontrun{
#' tokenizer <- hf_load_tokenizer("distilbert-base-uncased")
#' tokenizer$tokenize("Hello from R")
#' }
#' @export
#' @seealso
#' \url{https://huggingface.co/docs/transformers/main/en/pipeline_tutorial}
hf_load_tokenizer <- function(model_id, ...) {
  hf_import_autotokenizer()

  tokenizer <- reticulate::py$AutoTokenizer$from_pretrained(model_id, ...)

  return(tokenizer)
}


#' Try to set device to GPU for accelerated computation
#'
#' This function currently depends on having a working installation of torch for your GPU in this environment.
#' If running an Apple silicon GPU, you'll need the native mac M+ build (ARM binary). You will also need rust and other transformers dependencies.
#' As you need to make sure that everything that needs to be on the GPU (tensors, model, pipeline etc.), is on the GPU, we currently recommend this for advanced users only.
#' We will be working on integrating this fully with the installation and build of the huggingfaceR environment.
#'
#' @return a device that models, pipelines, and tensors can be sent to.
#' @export
#'
#' @examples
#' \dontrun{
#' device <- hf_set_device()
#' }
hf_set_device <- function(){

  result <-
    tryCatch({
      #Check that torch is imported, if not report an error - can re-work this to cater for ARM & x86 builds
      if(!"torch" %in% names(reticulate::py)){
        return("Attempt to set device failed. This function requires torch to be loaded.")
      }

    }, error = function(e) e)

  if ("error" %in% class(result)){
    return("You'll need a working version of torch in your environment to run this function.")
  } else if (reticulate::py$torch$has_cuda){
    return( reticulate::py$torch$device('cuda'))
  } else if (
    #Check we're on arm 64 machine, and that torch version has mps
    Sys.info()["machine"] == "arm64" &
    "has_mps" %in% names(reticulate::py$torch) &
    reticulate::py$torch$has_mps){
    return(reticulate::py$torch$device('mps'))

  } else {
    message("device is being set to CPU because neither CUDA nor MPS were detected")
    return(reticulate::py$torch$device('cpu'))}

}


#' Load a pre-trained AutoModel object from Hugging Face
#'
#' @param model_id model_id The id of the model given in the url by https://huggingface.co/model_name.
#' @param ... sent to AutoModel.from_pretrained()
#'
#' @return a pre-trained model object
#' @export
#'
#' @examples
#' \dontrun{
#' model <- hf_load_model("distilbert-base-uncased")
#' }
hf_load_model <- function(model_id, ...){
  hf_import_automodel()

  model <- reticulate::py$AutoModel$from_pretrained(model_id, ...)

  message(glue::glue("\n\n{model_id} is ready", .trim = FALSE))
  return(model)
}


#' Load a Transformers Model for a Specific Task
#'
#' Load a Python model when you need direct access to its configuration
#' or weights. The active Python environment must have Transformers and
#' a compatible backend installed. The first call may download model files.
#'
#' @param model_type Name of a Transformers AutoModel class that matches
#'   the task, such as \code{"AutoModelForQuestionAnswering"}.
#' @param model_id Hub model ID or local directory passed to
#'   \code{from_pretrained()}.
#' @param use_auth_token Optional read token passed as \code{token} to
#'   Transformers. Leave it as \code{NULL} to use the Python client's
#'   default authentication. For private models, obtain the value from
#'   \code{Sys.getenv("HF_TOKEN")} instead of storing it in source code.
#' @returns A Python model object accessed through \pkg{reticulate}.
#' @export
#'
#' @examples
#' \dontrun{
#' model <- hf_load_AutoModel_for_task(
#'   model_type = "AutoModelForSequenceClassification",
#'   model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest"
#' )
#' model$config$num_labels
#' }
#' @seealso \code{\link{hf_load_pipeline}()},
#'   \url{https://huggingface.co/docs/transformers/model_doc/auto}
hf_load_AutoModel_for_task <- function(model_type = "AutoModelForSequenceClassification",
                                       model_id, use_auth_token = NULL) {
  transformers <- reticulate::import("transformers")
  model_class <- reticulate::py_get_attr(transformers, model_type)
  model_class$from_pretrained(model_id, token = use_auth_token)
}



# ß#' examples
# ß#' model <- hf_load_model('facebook/bart-large-mnli')
# ß#' model$task
# ß#' model("Joe is eating a donut and enjoying himself.", c("happy", "neutral", "sad"))
