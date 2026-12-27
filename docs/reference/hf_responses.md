# Call the Responses or Messages API

Use the router's OpenAI-compatible Responses API (beta) or its
Anthropic-compatible Messages API. These functions preserve the native
payloads, including tool calls, content blocks and usage. No tools are
run locally. Tools such as remote MCP servers may be invoked by the
service.

## Usage

``` r
hf_responses(
  input,
  model = hf_default_model("chat"),
  instructions = NULL,
  max_output_tokens = NULL,
  reasoning = NULL,
  token = NULL,
  stream = FALSE,
  callback = NULL,
  session_id = NULL,
  endpoint_url = NULL,
  ...
)

hf_messages(
  messages,
  model = hf_default_model("chat"),
  system = NULL,
  max_tokens = 1024L,
  token = NULL,
  stream = FALSE,
  callback = NULL,
  session_id = NULL,
  endpoint_url = NULL,
  ...
)
```

## Arguments

- input:

  A string or an unnamed list of Responses input items, including
  messages, images or tool results.

- model:

  Character string. Model ID from Hugging Face Hub. Default:
  "meta-llama/Llama-3.1-8B-Instruct". Append \`:fastest\` for
  throughput, \`:cheapest\` for price, or a \`:provider\` suffix to
  select a specific provider (e.g.,
  "meta-llama/Llama-3.1-8B-Instruct:together").

- instructions, system:

  Optional instructions in the respective API format.

- max_output_tokens:

  Optional output budget for Responses.

- reasoning:

  Optional Responses reasoning settings, for example \`list(effort =
  "low")\`.

- token:

  Character string or NULL. API token for authentication.

- stream:

  Request server-sent events.

- callback:

  Optional function receiving each decoded event when streaming.

- session_id:

  Optional UUID sent in X-HF-Session-Id to keep a conversation on one
  provider for prompt caching. Reuse it only within that conversation.

- endpoint_url:

  Optional router base URL, with or without /v1.

- ...:

  Additional named request fields in the selected API's format, such as
  tools, tool_choice, text, temperature or metadata.

- messages:

  An unnamed list of Messages API messages with role and content fields,
  or a string for one user turn.

- max_tokens:

  Required output budget for Messages, including thinking.

## Value

The decoded API object. With \`stream = TRUE\`, returns a list of events
in order, or invisible NULL when a callback consumes them.

## See also

<https://huggingface.co/docs/inference-providers/guides/responses-api>,
<https://huggingface.co/docs/inference-providers/guides/messages-api>

## Examples

``` r
if (FALSE) { # \dontrun{
reply <- hf_responses("Give an example of a prime number.")
reply$output
hf_messages("Name a city in Peru.", stream = TRUE, callback = function(event) {
  if (identical(event$delta$type, "text_delta")) cat(event$delta$text)
})
} # }
```
