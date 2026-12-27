# Chat, Conversations, and Text Generation

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`

Hosted inference can incur charges. Run calls individually. Model
outputs and provider availability can change.

## Introduction

huggingfaceR provides access to open-source large language models (LLMs)
through the Hugging Face Inference Providers API. You can ask questions,
hold multi-turn conversations, generate text continuations, and probe
masked language models – all without downloading model weights or
managing GPU resources.

The package default for chat and generation is
`meta-llama/Llama-3.1-8B-Instruct`. Check
[`hf_router_models()`](https://farach.github.io/huggingfaceR/reference/hf_router_models.md)
for current providers and supported parameters before choosing a model.

## Pick a response format

Start with
[`hf_chat()`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)
for a single-row tibble. Ask for details to see the finish reason and
the usage record. A finish reason of `"length"` signals that the model
hit a limit. Cached token counts are optional.

\
`reply`` ``<-`` `[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(``"Name one base R function for counting rows."``,`\
`                 max_tokens ``=`` ``32``, details ``=`` ``TRUE``)`\
`reply``[`[`c`](https://rdrr.io/r/base/c.html)`(``"content"``, ``"finish_reason"``)``]`\
`reply``$``usage``[[``1``]``]`

Use
[`hf_responses()`](https://farach.github.io/huggingfaceR/reference/hf_responses.md)
for the Responses API (beta). The output can contain several items,
including reasoning and tool calls. Filter for messages before reading
their content.

\
`result`` ``<-`` `[`hf_responses`](https://farach.github.io/huggingfaceR/reference/hf_responses.md)`(`\
`  ``"Which function counts rows in an R data frame?"``,`\
`  instructions ``=`` ``"Reply with the function name only."``,`\
`  max_output_tokens ``=`` ``64`\
`)`\
`messages`` ``<-`` `[`Filter`](https://rdrr.io/r/base/funprog.html)`(``function``(``x``)`` `[`identical`](https://rdrr.io/r/base/identical.html)`(``x``$``type``, ``"message"``)``, ``result``$``output``)`\
`if`` ``(`[`length`](https://rdrr.io/r/base/length.html)`(``messages``)``)`` ``messages``[[``1``]``]``$``content`

Use
[`hf_messages()`](https://farach.github.io/huggingfaceR/reference/hf_responses.md)
for Anthropic-style content blocks. Here the output budget is 64 tokens.
Set `stream = TRUE` to receive decoded events instead. A callback
consumes the events as they arrive.

\
`blocks`` ``<-`` `[`hf_messages`](https://farach.github.io/huggingfaceR/reference/hf_responses.md)`(`\
`  ``"Which function counts columns in R?"``,`\
`  system ``=`` ``"Reply with the function name only."``, max_tokens ``=`` ``64`\
`)`\
`blocks``$``content`

## Keep a conversation on one session

Reuse a session UUID and keep the system prompt unchanged across turns.
This gives providers that support prompt caching a chance to reuse the
prefix. Generate a new UUID for each unrelated conversation. The history
still lives in the R object.

\
`tutor`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(`\
`  system ``=`` ``"Answer in one short sentence."``,`\
`  session_id ``=`` ``"537c98c5-42c2-4c7a-98bc-2d60c781f1f4"`\
`)`\
`tutor`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``tutor``, ``"How do I count rows in R?"``, max_tokens ``=`` ``48``)`\
`tutor`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``tutor``, ``"And columns?"``, max_tokens ``=`` ``48``)`\
[`tail`](https://rdrr.io/r/utils/head.html)`(``tutor``$``history``, ``1``)``[[``1``]``]``$``content`

For models with configurable reasoning, check the selected provider’s
`supported_parameters` in
[`hf_router_models()`](https://farach.github.io/huggingfaceR/reference/hf_router_models.md).
Chat uses `reasoning_effort = "low"` and Responses uses
`reasoning = list(effort = "low")` when the provider supports that
level.

## Single-Turn Chat with hf_chat()

### Basic Question-Answer

[`hf_chat()`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)
sends a single message to a language model and returns the response as a
tibble.

\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(``"What are the main differences between R and Python for data analysis?"``)`

The returned tibble includes the model’s response (`content`), the model
identifier, and token usage when the provider supplies it.

### System Prompts

System prompts define the model’s behavior, personality, or domain
expertise. They are sent before the user message and persist for the
duration of the request.

\
`# Act as a domain expert`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"What is p-hacking?"``,`\
`  system ``=`` ``"You are a statistics professor. Explain concepts precisely`\
`            but accessibly, using real-world examples."`\
`)`\
\
`# Constrain output format`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"List three advantages of version control"``,`\
`  system ``=`` ``"Respond in bullet points. Be concise -- no more than one sentence per point."`\
`)`\
\
`# Set a persona`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"How should I structure a data analysis project?"``,`\
`  system ``=`` ``"You are a senior R developer who follows tidyverse conventions`\
`            and emphasizes reproducibility."`\
`)`

### Controlling Generation Parameters

Two parameters give you direct control over the model’s output:

- **`max_tokens`**: The maximum number of tokens in the response.
  Increase for detailed answers, decrease for concise ones.
- **`temperature`**: Controls randomness. Values near 0 produce
  deterministic, focused output. Values near 2 produce more creative,
  varied responses.

\
`# Short, focused answer`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Define overfitting in one sentence."``,`\
`  max_tokens ``=`` ``50``,`\
`  temperature ``=`` ``0.1`\
`)`\
\
`# Longer, more creative response`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Write a haiku about data science."``,`\
`  max_tokens ``=`` ``100``,`\
`  temperature ``=`` ``1.5`\
`)`

## Multi-Turn Conversations

### Creating a Conversation

[`hf_conversation()`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)
creates a persistent conversation object that maintains message history
across turns. Each call to
[`chat()`](https://farach.github.io/huggingfaceR/reference/chat.md)
appends the new exchange and sends the full history to the model,
enabling context-aware responses.

\
`convo`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(`\
`  system ``=`` ``"You are a helpful R programming tutor. Give concise answers with`\
`            code examples when appropriate."`\
`)`

### Adding Messages

Use the
[`chat()`](https://farach.github.io/huggingfaceR/reference/chat.md)
generic to add user messages and receive responses.

\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``convo``, ``"How do I read a CSV file in R?"``)`\
\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``convo``, ``"What if the file uses semicolons as delimiters?"``)`\
\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``convo``, ``"How do I handle missing values during import?"``)`

Notice that the model’s third response builds on the earlier context
about file reading, even though the question alone is ambiguous.

### Inspecting the Conversation

Print the conversation object to see the full history:

\
[`print`](https://rdrr.io/r/base/print.html)`(``convo``)`

### Practical Example: Iterative Analysis Assistant

The model sees the column names in the prompt. It has no access to the
local `sales` table. Ask for R code, review it, then calculate the
answer in your own session.

\
`analyst`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(`\
`  system ``=`` ``"You are a data analysis assistant. The user has a tibble called`\
`            'sales' with columns: date, region, product, revenue, quantity.`\
`            Help them explore and analyze this data using tidyverse functions."`\
`)`\
\
`analyst`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``analyst``, ``"Write R code to calculate monthly revenue by region."``)`\
`analyst`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``analyst``, ``"Now add a 3-month rolling average"``)`\
`analyst`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(``analyst``, ``"Write R code to rank regions by year-over-year revenue growth."``)`

## Text Generation with hf_generate()

### Prompt Completion

[`hf_generate()`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)
takes a text prompt and returns a continuation. Unlike
[`hf_chat()`](https://farach.github.io/huggingfaceR/reference/hf_chat.md),
it does not use a conversational format – it simply extends the input
text.

\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(``"The three most important principles of tidy data are"``)`

### Controlling Length and Creativity

\
`# Longer generation`\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(`\
`  ``"Once upon a time in a small village nestled in the mountains,"``,`\
`  max_new_tokens ``=`` ``200``,`\
`  temperature ``=`` ``0.8`\
`)`\
\
`# Lower sampling variability`\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(`\
`  ``"The formula for standard deviation is"``,`\
`  max_new_tokens ``=`` ``100``,`\
`  temperature ``=`` ``0.1`\
`)`

### Nucleus Sampling with top_p

The `top_p` parameter (nucleus sampling) restricts generation to tokens
whose cumulative probability exceeds the threshold. Lower values produce
more focused text; higher values allow more diversity.

\
`# Conservative: only consider the most likely tokens`\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(`\
`  ``"The best way to learn R programming is"``,`\
`  top_p ``=`` ``0.5``,`\
`  temperature ``=`` ``0.7`\
`)`\
\
`# Permissive: consider a wider range of tokens`\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(`\
`  ``"The best way to learn R programming is"``,`\
`  top_p ``=`` ``0.95``,`\
`  temperature ``=`` ``0.7`\
`)`

### Batch Generation

Pass a character vector to generate completions for multiple prompts in
one call.

\
`prompts`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"The advantages of functional programming include"``,`\
`  ``"Reproducible research requires"``,`\
`  ``"The tidyverse philosophy emphasizes"`\
`)`\
\
[`hf_generate`](https://farach.github.io/huggingfaceR/reference/hf_generate.md)`(``prompts``, max_new_tokens ``=`` ``60``)`

## Fill-in-the-Blank with hf_fill_mask()

### Basic Usage

[`hf_fill_mask()`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)
uses masked language models (like BERT) to predict a missing word in
context. Replace the target word with `[MASK]` and the model returns its
top predictions.

\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"The capital of France is [MASK]."``)`

The `filled` column shows the complete sentence with each prediction
substituted in place of the mask token.

### Controlling Predictions with top_k

\
`# Get only the top 3 predictions`\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"R is a [MASK] for statistical computing."``, top_k ``=`` ``3``)`

### Different Mask Tokens

BERT-family models use `[MASK]`, but other architectures use different
tokens. The `mask_token` parameter lets you specify the correct token
for your model.

\
`# RoBERTa uses <mask> instead of [MASK]`\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(`\
`  ``"Data science is a <mask> field."``,`\
`  model ``=`` ``"FacebookAI/roberta-base"``,`\
`  mask_token ``=`` ``"<mask>"`\
`)`

### Use Cases for Fill-Mask

Fill-mask models are useful beyond simple word prediction:

\
`# Explore word associations`\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"In machine learning, the opposite of overfitting is [MASK]."``)`\
\
`# Probe model knowledge`\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"The R programming language was created by [MASK]."``)`\
\
`# Test linguistic expectations`\
[`hf_fill_mask`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md)`(``"After the storm, the sky became [MASK]."``)`

## Using Different Models

### Specifying a Model

Any chat model that an Inference Provider serves can be used with
[`hf_chat()`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)
and
[`hf_generate()`](https://farach.github.io/huggingfaceR/reference/hf_generate.md).
These requests go through the OpenAI-compatible router, which picks a
provider such as Groq or Together for you. The first-party
`hf-inference` provider has focused on CPU tasks such as classification
and embeddings since July 2025, so it no longer serves chat models. For
[`hf_fill_mask()`](https://farach.github.io/huggingfaceR/reference/hf_fill_mask.md),
check that the provider serves your chosen model for that task.

\
`# Choose a model after checking provider availability`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Explain the bias-variance tradeoff"``,`\
`  model ``=`` ``"mistralai/Mistral-7B-Instruct-v0.3"`\
`)`\
\
`# Use a specific provider with the :provider suffix`\
[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"What is tidymodels?"``,`\
`  model ``=`` ``"meta-llama/Llama-3-8B-Instruct:together"`\
`)`

### Finding Available Models

\
`# Text generation models that at least one Inference Provider serves`\
[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``task ``=`` ``"text-generation"``, inference_provider ``=`` ``"all"``, limit ``=`` ``10``)`\
\
`# Models served by particular providers`\
[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``inference_provider ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"groq"``, ``"cerebras"``)``, limit ``=`` ``10``)`\
\
`# Browse fill-mask models`\
[`hf_search_models`](https://farach.github.io/huggingfaceR/reference/hf_search_models.md)`(``task ``=`` ``"fill-mask"``, sort ``=`` ``"downloads"``, limit ``=`` ``5``)`

Use
[`hf_list_providers()`](https://farach.github.io/huggingfaceR/reference/hf_list_providers.md)
to see which providers serve one model.

## Data Frame Integration

LLM functions can be used within tidyverse pipelines, though keep in
mind that each row triggers an API call.

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`\
\
`products`` ``<-`` `[`tibble`](https://tibble.tidyverse.org/reference/tibble.html)`(`\
`  name ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"Ergonomic Keyboard"``, ``"Noise-Canceling Headphones"``, ``"Standing Desk"``)``,`\
`  features ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`    ``"split layout, mechanical switches, wrist rest"``,`\
`    ``"40-hour battery, ANC, Bluetooth 5.0"``,`\
`    ``"electric height adjustment, memory presets, cable tray"`\
`  ``)`\
`)`\
\
`# Generate descriptions for each product`\
`products`` ``|>`\
`  `[`mutate`](https://dplyr.tidyverse.org/reference/mutate.html)`(`\
`    description ``=`` ``purrr``::`[`map_chr`](https://purrr.tidyverse.org/reference/map.html)`(`[`paste`](https://rdrr.io/r/base/paste.html)`(``name``, ``"-"``, ``features``)``, ``function``(``prompt``)`` ``{`\
`      ``result`` ``<-`` `[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`        `[`paste`](https://rdrr.io/r/base/paste.html)`(``"Write a one-sentence product description for:"``, ``prompt``)``,`\
`        max_tokens ``=`` ``50``,`\
`        temperature ``=`` ``0.7`\
`      ``)`\
`      ``result``$``content``[``1``]`\
`    ``}``)`\
`  ``)`

## See Also

- [Getting
  Started](https://farach.github.io/huggingfaceR/articles/getting-started.md)
  – installation and authentication.
- [Hub Discovery, Datasets, and Tidymodels
  Integration](https://farach.github.io/huggingfaceR/articles/hub-datasets-and-modeling.md)
  – finding LLM models on the Hub.
- [Text
  Classification](https://farach.github.io/huggingfaceR/articles/text-classification.md)
  – when you need structured labels rather than free-form text.
