# Structured Extraction and Tool Calling

\
[`library`](https://rdrr.io/r/base/library.html)`(`[`huggingfaceR`](https://farach.github.io/huggingfaceR/)`)`\
[`library`](https://rdrr.io/r/base/library.html)`(`[`dplyr`](https://dplyr.tidyverse.org)`)`

## Check the extracted fields

Hosted calls can incur charges. Run the examples individually, starting
with the two synthetic notes. Compare each extracted name, city and role
with the source. A response can match the schema and still contain
errors.

Chat models are useful for summarizing messy text, but analysis usually
needs columns.
[`hf_extract()`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)
asks a chat model for JSON that conforms to a schema and returns one
tidy row per input.

\
`notes`` ``<-`` `[`c`](https://rdrr.io/r/base/c.html)`(`\
`  ``"Amelie is a chef in Paris who mentions burnout."``,`\
`  ``"Jordan is a nurse in Seattle who mentions staffing."`\
`)`\
\
[`hf_extract`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)`(`\
`  ``notes``,`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``name ``=`` ``"string"``, occupation ``=`` ``"string"``, city ``=`` ``"string"``, theme ``=`` ``"string"``)``,`\
`  max_tokens ``=`` ``120`\
`)`

The lightweight schema form is enough for many workflows. Use a full
JSON Schema list when you need enums, descriptions, or nested objects.

\
`schema`` ``<-`` `[`list`](https://rdrr.io/r/base/list.html)`(`\
`  type ``=`` ``"object"``,`\
`  properties ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(`\
`    name ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``type ``=`` ``"string"``)``,`\
`    sentiment ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``type ``=`` ``"string"``, enum ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"positive"``, ``"neutral"``, ``"negative"``)``)``,`\
`    urgency ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``type ``=`` ``"number"``)`\
`  ``)``,`\
`  required ``=`` `[`c`](https://rdrr.io/r/base/c.html)`(``"name"``, ``"sentiment"``, ``"urgency"``)``,`\
`  additionalProperties ``=`` ``FALSE`\
`)`\
\
[`hf_extract`](https://farach.github.io/huggingfaceR/reference/hf_extract.md)`(``"Priya needs help today but likes the program."``, ``schema``)`

## Tool definitions

[`hf_tool()`](https://farach.github.io/huggingfaceR/reference/hf_tool.md)
builds OpenAI-compatible function definitions for models/providers that
support tool calling. The default chat model is chosen for easy first
calls; for tools, use a tool-capable model such as
`Qwen/Qwen2.5-72B-Instruct`.

\
`add_tool`` ``<-`` `[`hf_tool`](https://farach.github.io/huggingfaceR/reference/hf_tool.md)`(`\
`  ``"add"``,`\
`  ``"Add two numbers."``,`\
`  `[`c`](https://rdrr.io/r/base/c.html)`(``x ``=`` ``"number"``, y ``=`` ``"number"``)`\
`)`\
\
`res`` ``<-`` `[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Use the add tool to add x=2 and y=3."``,`\
`  model ``=`` ``"Qwen/Qwen2.5-72B-Instruct"``,`\
`  tools ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``add_tool``)``,`\
`  tool_choice ``=`` ``"auto"``,`\
`  temperature ``=`` ``0`\
`)`\
\
`res``$``tool_calls`

## Running tools in a conversation

[`hf_run_tools()`](https://farach.github.io/huggingfaceR/reference/hf_run_tools.md)
executes tool calls requested by the assistant, appends tool result
messages, and asks the model for the final answer. Review requested
arguments first. This example exposes only arithmetic. Keep file
changes, payments and external messages behind a separate confirmation
step.

\
`convo`` ``<-`` `[`hf_conversation`](https://farach.github.io/huggingfaceR/reference/hf_conversation.md)`(``model ``=`` ``"Qwen/Qwen2.5-72B-Instruct"``)`\
`convo`` ``<-`` `[`chat`](https://farach.github.io/huggingfaceR/reference/chat.md)`(`\
`  ``convo``,`\
`  ``"Use the add tool to add x=2 and y=3, then tell me the answer."``,`\
`  tools ``=`` `[`list`](https://rdrr.io/r/base/list.html)`(``add_tool``)``,`\
`  tool_choice ``=`` ``"auto"``,`\
`  temperature ``=`` ``0`\
`)`\
\
`convo`` ``<-`` `[`hf_run_tools`](https://farach.github.io/huggingfaceR/reference/hf_run_tools.md)`(`\
`  ``convo``,`\
`  `[`list`](https://rdrr.io/r/base/list.html)`(``add ``=`` ``function``(``x``, ``y``)`` ``x`` ``+`` ``y``)``,`\
`  temperature ``=`` ``0`\
`)`\
\
`convo``$``history`

## Streaming callbacks

Set `stream = TRUE` to receive deltas as they arrive. When `callback` is
omitted, deltas print to the console.

\
`pieces`` ``<-`` `[`character`](https://rdrr.io/r/base/character.html)`(``)`\
\
`answer`` ``<-`` `[`hf_chat`](https://farach.github.io/huggingfaceR/reference/hf_chat.md)`(`\
`  ``"Reply with exactly: OK"``,`\
`  stream ``=`` ``TRUE``,`\
`  details ``=`` ``TRUE``,`\
`  callback ``=`` ``function``(``delta``)`` ``pieces`` ``<<-`` `[`c`](https://rdrr.io/r/base/c.html)`(``pieces``, ``delta``)``,`\
`  temperature ``=`` ``0``,`\
`  max_tokens ``=`` ``8`\
`)`\
\
[`stopifnot`](https://rdrr.io/r/base/stopifnot.html)`(`[`identical`](https://rdrr.io/r/base/identical.html)`(`[`paste0`](https://rdrr.io/r/base/paste.html)`(``pieces``, collapse ``=`` ``""``)``, ``answer``$``content``[[``1``]``]``)``)`\
`answer``$``finish_reason`\
`answer``$``usage``[[``1``]``]`

The callback receives text fragments. The final row also contains any
tool calls that arrived in fragments and the usage record when the
provider sent one. Inspect that row before deciding which tools to run.
