# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog and this project adheres to Semantic Versioning.

## [Unreleased]

### Added

- **Keep each job's session, user and tenant ids separate in background workers** - Ids set with `set_session_id`, `set_user_id` and `set_tenant_id` stay on the thread or asyncio task, so a worker could record a job under the previous job's user or tenant. `Netra.session_scope(session_id=..., user_id=..., tenant_id=...)` applies ids to a `with` block and restores the previous ones on exit; `None` keeps the outer id and `""` removes it for the block. `Netra.clear_session_context()` removes all three. The `set_*` methods are unchanged.

  ```python
  with Netra.session_scope(user_id=job.user_id, tenant_id=job.tenant_id):
      handle(job)
  ```

- **Turn off call audio on its own** - `NETRA_AUDIO_CAPTURE=false` turns off LiveKit call audio and keeps transcripts. It can't turn audio back on when `trace_content` is off. The startup log line says why audio capture is off.
- **Cohere 6 and 7, and current Mistral and Cartesia versions, are now traced** - Their calls, tokens and cost start to appear. Cohere needs 5.8.0 or newer. On a Cartesia text-to-speech websocket, each request has its own span, and the requests that share a `context_id` have one together, with all their text, until their audio was received; before, the whole connection had one with the first text only. The speech-to-text websockets of the releases that have `cartesia.resources` are not traced. An installed library that Netra cannot trace gives one message when it is first imported.

### Removed

- **Breaking: indexed `gen_ai.prompt.N.*` / `gen_ai.completion.N.*` attributes** - Each span carries its conversation only as JSON arrays of `{role, content}` messages in `input` and `output`. The indexed attributes are no longer exported, including ones written by third-party instrumentations (they are folded into `input` / `output`). Evaluator mappings and dashboards that read them must read the span's `input` / `output` instead, for example `metadata."gen_ai.completion.0.content"` becomes `output[0].content` and `metadata."gen_ai.prompt.1.content"` becomes `input[1].content`. Requires a Netra platform release that reads span `input`/`output`.

### Changed

- **Long conversations stay valid JSON** - When `input`/`output` exceed `NETRA_ATTRIBUTE_MAX_LEN`, long contents are shortened and marked `__truncated__`. When that isn't enough, the oldest messages are dropped.
- **One shape for tool calls** - A tool call is recorded as an assistant entry whose `content` is `{"name", "arguments"}`, and a tool result as a `tool` entry; both carry the call id as `tool_call_id` when there is one. Exceptions: Cohere records no tool-call entries, only the response text; Pydantic AI records tool calls only in its own `pydantic_ai.*` attributes, not in `input`/`output`; Agno tool results have no `tool_call_id`.

- **Pydantic AI tokens are recorded on each model reply instead of on the run** - Each reply is counted once, on the span of the node that handles it or on a new `pydantic_ai.model_response` span, with the model that sent it. So cost is right for runs that use several models, and for agents that call other agents. The tokens read from and written to the prompt cache are recorded too, so that they are priced at their own rates. If the call to the provider is traced too and has the tokens, they stay on the span of that call, such as `openai.chat`, and the reply's span has none. `cost_excluded_instruments` removes tokens only from the instrumentations it names: with `OPENAI` alone, the reply's span has the tokens, so to report the cost yourself, exclude both the provider and `PYDANTIC_AI`. Two rare cases count too few tokens, when the model that answers is not traced: a `FallbackModel` that rejected the reply of a traced provider first, and a capability that calls a traced provider inside `wrap_model_request`. The `pydantic_ai.agent.run`, `run_sync`, `run_stream` and `iter` spans no longer have `gen_ai.usage.*` or `llm.usage.*`; add up the replies and provider calls instead. Replies of failed and cancelled runs are counted too.
- **DSPy calls that fail now raise** - They used to return `None`. Code that checks for `None` must catch the exception instead.
- **Failed streams are marked as errors, and streams stopped early as cancelled** - Both used to be recorded as successful or not at all, so error rates may rise.
- **Decorated functions that raise are marked ERROR** - Netra already counted them as errors, so its error rate does not change because of this. Other tools that read the span status will show more errors. Functions stopped by Ctrl-C, `sys.exit` or cancellation used to lose their trace and now have one. Ctrl-C and a non-zero exit count as errors, except that Ctrl-C under `asyncio.run` cancels the running task and so counts as cancelled; cancelled ones, and generators whose reader stops early, carry `netra.entity.cancelled` and do not.
- **Spans started between the items of a decorated generator are no longer its children** - The span of a decorated generator or streaming response is current only while the next item is produced. Before, stopping an async generator early left its span as the parent of everything traced afterwards. For the same reason, `Netra.set_input`, `Netra.set_output`, `Netra.set_custom_attributes` and custom events that the reader sends between items no longer reach the generator's span; call them inside the generator. Session, user and tenant ids, `Netra.prompts.use_prompt` and `suppress_instrumentation()` that the reader sets before or between items still apply to the spans that the generator starts afterwards. An id set after the first item is no longer recorded on the generator's own span.
- **The span of a decorated generator function starts at its first item** - It used to start at the call. Its parent is still the span that was active at the call. A generator that is never read records no span; before, its span was never finished.

### Fixed

- **Pydantic AI 2.x works** - `run_sync` uses the library's own event loop handling, `Agent.run` returns Pydantic AI's own result object, and an agent without a name is no longer named `self`.
- **OpenAI calls no longer fail when `reasoning` is unset**
- **Anthropic calls are counted once** - `anthropic` 1.14.0 and newer makes its own span for each call, next to Netra's, and both had the token usage, so tokens and cost were added twice. Older versions are not affected.
  - The tokens and cost are on Netra's span, `anthropic.chat`, with the messages, for `create` calls and for streams from `create` or `messages.stream` that are read to the end or cancelled while waiting for the next event. With these versions, streamed output no longer includes the count from the first event as well.
  - They are on the library's span, `anthropic.messages.create`, when Netra's span has no usage or may not be exported: `parse`, `beta.messages.stream`, streams that are left early, read with `get_final_text()`, or opened through `with_raw_response` or `with_streaming_response`, and calls whose `anthropic.chat` span is blocked or not allowed by `root_instruments`. For such a call without a surrounding span, the library's span is in a trace of its own.
  - `cost_excluded_instruments={InstrumentSet.ANTHROPIC}` now covers the library's span too, and tokens written to the prompt cache are counted on it.
  - LangChain calls that are not streamed are counted once too, on the library's span. **Streamed LangChain calls to Anthropic (`stream`, `astream`) are still counted twice.**
- **The process no longer freezes when a discarded generator still has a span open** - Python's garbage collector can end such a span while the same thread is inside a Netra span processor or exporter. That thread then waited for its own lock forever, and so did every other thread that ended a span.
- **API keys and headers are trimmed** - A key with a trailing newline now works. One with other control characters is ignored, with a message that never shows the value. Entries in `NETRA_HEADERS` that OpenTelemetry can't parse were never sent, but were logged with their value; now the message leaves the value out.
- **Decorated generators keep `send()`, `throw()`, `return` values and cleanup** - They reach the decorated generator, sync or async, so `contextlib.contextmanager` works over a `@task` generator. When the reader stops early, the generator is closed before its span ends.
- **Audio upload stops after the first rejected request** - Audio is sent one request at a time until the endpoint accepts one, so a bad key usually costs a single request. It can cost up to four when the call ends before the rejection arrives. The request that ends the session waits until every chunk has been answered, or until about one second before the shutdown deadline, so one slow upload can't lose the recording. With a slow endpoint, shutdown can wait longer than before, but still at most 30 seconds.
- **Email scrubbing no longer slows down on long text** - The email pattern now takes linear time.
- **Speech responses recorded as output** - Cartesia, ElevenLabs and Deepgram responses and transcripts are written to `output`.
- **SDK object content kept** - Message content such as Mistral or Cohere chunk lists is serialised as JSON instead of being dropped. Base64 images and files inside Mistral chunks are recorded as `[image]` / `[file]`.
- **Content tracing off keeps private content out of every span** - With `trace_content=False` or `NETRA_TRACE_CONTENT=false`, the OpenAI, LiteLLM, Groq, Cerebras, Google GenAI, DSPy, Google ADK, Agno, Claude Agent SDK, Pydantic AI, Cartesia, ElevenLabs, Deepgram, LiveKit, Honcho and Hermes Agent instrumentations no longer record messages, prompts, replies, tool-call arguments and results, transcripts or instructions. `@workflow`/`@agent`/`@task`/`@span` spans no longer record function inputs and outputs, HTTP client/server spans no longer record bodies, and values passed to `set_input`, `set_output`, `add_conversation` and `set_prompt` are not sent. A filter removes the known content attributes from every span just before export, including spans that Google ADK, Haystack, the Mistral client, Pydantic AI, LiteLLM, LangSmith, LlamaIndex, Chroma, Transformers and CrewAI write with their own OpenTelemetry code. Model, usage, ids, finish reasons, tool names, timings and status codes are still recorded, and so are error messages, stack traces, custom attributes, custom events, tool definitions and stop sequences. The README lists what is and isn't recorded. **If you already have the setting off, upgrading also stops these from being recorded:** SQL text and parameters (`db.statement`, `db.query.text`), URL query strings (the rest of the URL is kept), LiveKit call audio, the documents, metadata, vectors and filters of vector database calls (result ids, distances and scores are kept), Redis search queries and results, the words matched by Bedrock guardrails, command-line arguments (Click), DSPy call headers, and CrewAI goals, backstories, LLM settings, task descriptions and results. CrewAI task spans, which are named after the task description, are named `crewai.task`, so `blocked_spans` patterns on the description stop matching. With the setting on, which is the default, nothing changes.
- **Streamed tool-call replies recorded** - Groq, LiteLLM and Cerebras streams that reply only with tool calls now record one tool-call entry per call in `output`, with its `tool_call_id` and the choice's `finish_reason`; before, `output` was empty.
- **List content recorded as JSON** - Message content made of parts (text, images, files, audio) is recorded as JSON text instead of Python text for OpenAI (Chat Completions and Responses), LiteLLM, Groq, Cerebras, Google GenAI, Pydantic AI, DSPy and Agno, as Mistral already was. Cohere content-part lists, which were recorded as nested JSON, become JSON text the same way. Base64 images and files inside it become `[image]` / `[file]`, inline `input_audio` data becomes `[audio]` and remote URLs are kept, so a large image no longer pushes the text out of the length limit. Tool results get the same treatment. Plain string content is unchanged.
- **Tool calls kept next to text** - An Agno reply that has text and tool calls ("Let me check the weather" plus a call) records both, in input, output and streams; before, the tool calls were dropped.
- **Gemini function calls recorded** - `google-genai` function calls and function results are recorded as tool-call and tool-result entries in `input` and `output`, streams included; before, a reply that was only a function call left `output` empty. A call without `args` is recorded with `{}`.
- **Mistral tool calls recorded** - Mistral tool calls are recorded in `input`, `output` and streams, and whole calls that a stream sends at the same index stay separate.
- **Responses API output items passed back as input** - Items from `response.output` added to the next request's `input` (`input_list += response.output`) are recorded, so a tool result keeps its tool call.
- **Finish reason recorded on the span** - OpenAI, LiteLLM, Groq, Cerebras and Mistral chat replies record the first choice's finish reason as `llm.response.finish_reason` and `gen_ai.response.finish_reason`, as the JS SDK does, also when content tracing is off or the reply is empty (`length`, `content_filter`).
- **LiveKit turn registry no longer grows per call** - Ended `user_turn` spans are removed from the registry.
- **LiveKit greeting no longer becomes the trace input** - An `agent_turn` with no user message (the agent speaking first) gets no `input`, instead of one holding only the system instructions. A turn the user spoke in still reads `[system, user]`.
- **Mistral response objects recorded** - The response id and output are read from Mistral SDK response objects, not only from dicts.
- **Scrubbing keeps `input`/`output` valid JSON** - Sensitive values and keys inside JSON `input`/`output` are scrubbed one by one, so the JSON stays parseable; keys inside it don't trigger key-based scrubbing. JSON nested too deep to walk is scrubbed as text, and an attribute that fails to scrub is replaced with `[SCRUBBED]` instead of leaving the whole span unscrubbed.
- **Dataset methods return `None` on failure instead of raising** - `Netra.evaluation.create_dataset`, `add_dataset_item` and `get_dataset` return `None` and log the failure when the request fails, the SDK has no endpoint configured, or the response has no usable data; before, some of these cases raised an exception, returned an item with empty fields, or were not logged. `get_dataset` also skips items that are not objects, with a notice, instead of raising. Successful calls are unchanged.

### Security

- **Secrets are removed from headers and URLs** - Header and query parameter names that look like credentials (`x-goog-api-key`, `access_token`, `sig`, `code`) are exported as `[REDACTED]` or `REDACTED`, and `user:password@` is removed from URLs, including URLs in headers such as `Location` and `Referer`. Filters or evaluators that match on those values stop matching. Names in `NETRA_REDACT_HEADERS` now also apply to query parameters.
- **DSPy credentials are no longer exported** - `llm.headers` now holds only model settings, without `api_key`, `api_base` or custom options, and arguments and results named like credentials are recorded as `[REDACTED]`. An argument that can't be read is recorded as its type name and no longer makes the call fail or hides the other arguments. Arrays with more than 5,000 items (NumPy, PyTorch) are recorded as their type, shape and data type. Calling a DSPy tool no longer prints its arguments.
- **Breaking: session identity and `netra.*` baggage sent by callers is ignored by default** - Any client could send a `baggage` header to choose the session, user, tenant or custom attributes its request was recorded under, or to hide its spans. `session_id`, `user_id`, `tenant_id`, `custom_keys` and `custom.*` from incoming headers no longer reach spans or `baggage.get_baggage()`. Trace context and other baggage are still accepted, and child processes still inherit their parent's identity.

  **Services that receive identity from another service must now set `NETRA_TRUST_INBOUND_BAGGAGE=true`**, in addition to the sender listing them in `NETRA_PROPAGATE_BAGGAGE_HOSTS`. Set it only on services that untrusted clients can't reach, because it trusts every caller. It can only be set in the environment. Identity the app has already set is kept; a caller's value fills only what is missing. Custom attributes are kept or accepted as a set: if the app has already set `custom_keys` baggage, a caller's extra custom attributes aren't recorded. "Already set" includes values set at startup or left over from an earlier job, so long-running workers should set the identity for every job.

  `netra.*` control keys are never sent to or accepted from another host, whatever the settings, so `block_spans_local` no longer affects downstream services.

  Configure custom OpenTelemetry propagators before `Netra.init()`. If the global propagator is replaced afterwards, FastAPI requests are still filtered, but other server instrumentations may accept a caller's values.

## [1.5.1] - 2026-12-11

### Fixed

- **LangChain tracing no longer adds empty steps to agents built with `create_agent`** - The LangChain instrumentation (from traceloop) wrapped the `before_agent`, `before_model`, `after_model` and `after_agent` hooks, and their async versions, on LangChain's base `AgentMiddleware` class. LangChain adds a graph node only for the hooks a middleware overrides, and the wrapping made every middleware look as if it overrode all of them. So each middleware got a node for every hook, even the ones it never defined. An agent with 9 middlewares grew from 6 nodes to 40, and each model round cost about 20 graph steps instead of 2. Agents hit LangGraph's recursion limit (or their own step budget) after about a tenth of the rounds they managed without tracing. Netra now removes those wrappers right after the LangChain instrumentation is applied, so a traced agent has the same graph as an untraced one. The rest of the LangChain tracing is unchanged, and hooks a middleware defines are still traced as graph nodes. The only spans that go away are the `execute_task <Middleware>.<hook>` spans for hooks a middleware never defined, which did nothing.

## [1.5.0] - 2026-12-02

### Added

- **Dataset items have a name, and fetched items carry their name and tags** - `DatasetItem` has a new optional `name` field, which Netra shows as the test case name. `Netra.evaluation.add_dataset_item` sends it in the item's metadata as `scenarioName`, and `run_test_suite` does the same for local items (items without a dataset item ID). Items fetched from a dataset are sent by ID, so their name comes from the dataset itself. A `scenarioName` already set in `metadata` wins over `name`, and the caller's `metadata` dict is never changed. Items without a name are sent exactly as before. `Netra.evaluation.get_dataset` now also reads each item's `name` and `tags`, so `DatasetRecord` has a `name` (`None` when missing) and `tags` (an empty list when missing). Backends that do not return these fields are still supported. A name that is not a string is ignored, and so are tags that are not strings.

  ```python
  Netra.evaluation.add_dataset_item(dataset_id, DatasetItem(input="...", name="Refund flow", tags=["billing"]))
  ```

## [1.4.0] - 2026-11-27

### Added

- **`cost_excluded_instruments` keeps LLM cost from being counted twice** - Some applications already report the cost of an LLM call on their own span, for example in a proxy or gateway layer. If the provider's instrumentation also records usage, Netra counts the call twice. The new `Netra.init(cost_excluded_instruments=...)` parameter takes a set of `InstrumentSet` members. Spans from those instrumentations are exported without their usage attributes: `netra.usage`, every `gen_ai.usage.*` and `llm.usage.*` key, and `gen_ai.audio.duration`. So Netra records no cost or token counts for them. The model, prompts and completions are kept. `netra.usage.source` is not a usage attribute, so it is kept as well. A set containing `InstrumentSet.ALL` excludes every instrumentation. The default is `None`, which excludes nothing, so existing setups export the same spans as before. Spans created with `Netra.start_span` or the decorators are never affected, so usage set on them is still priced. **This applies only to spans from instrumentations.** A decorator or `Netra.start_span` tracer whose name happens to match an instrumentation, such as `openai` or `litellm`, keeps its usage attributes. The usage attributes are removed when the span ends, just before export. This also covers attributes passed when the span is created and the token aliases that Netra adds later. If removing them fails, the span is still exported and the error is logged in debug mode.

  ```python
  Netra.init(cost_excluded_instruments={InstrumentSet.OPENAI, InstrumentSet.LITELLM})
  ```

### Changed

- **Hermes Agent turns are now agent entities** - Each `hermes-agent.turn` and `hermes-agent.subagent.turn` span now opens an agent entity named after the span, the same way an `@agent`-decorated function does. The turn span and every span started inside it, such as LLM calls and tool calls, now carry `netra.agent.name`, so Hermes runs appear in the Agents dashboard and can be selected by agent in online evals. Before, only `netra.span.type: "AGENT"` was set, and the spans had no agent name. The span is still created by the Hermes instrumentation's own tracer, so `root_instruments` and `block_instruments` apply to it as before. The agent entity is removed when the turn ends, including when it raises. **Every Hermes agent is reported under one of these two names**, so separate Hermes agents in one project are not told apart by agent name. When a Hermes turn runs inside an application's own `@agent` span, spans inside the turn take the Hermes name, so they count towards `hermes-agent.turn` in the Agents dashboard instead of the application's agent. The application's own span keeps its name, so online evals scoped to that agent still match the trace.

### Fixed

- **Spans from instrumentations whose scope is not named after their `InstrumentSet` value are recognised again** - Netra used to work out which instrumentation produced a span from the last segment of its instrumentation scope. Many scopes do not end with the `InstrumentSet` value. Some are named after the library's package, such as `netra.instrumentation.mistralai` for `mistral_ai`, `netra.instrumentation.cohere` for `cohere_ai` and `opentelemetry.instrumentation.llamaindex` for `llama_index`. Others come from a submodule, such as `opentelemetry.instrumentation.crewai.instrumentation` and `opentelemetry.instrumentation.mcp.instrumentation`. These spans had two problems:
  - They got no `netra.instrumentation.name` attribute.
  - Their root spans, and everything under them, were dropped, even when the instrumentation was in `root_instruments`. This includes Mistral, Cohere, Pydantic AI, LlamaIndex, MCP and CrewAI, which are all in the default root allow-list.

  The instrumentation is now taken from the package segment of the scope. `InstrumentSet` members whose package name differs from their value say so, so these scopes resolve correctly: `AIOHTTP` (`aiohttp_client`), `CHROMA` (`chromadb`), `COHEREAI` (`cohere`), `CREW` (`crewai`), `KAFKA_PYTHON` (`kafka`), `LLAMA_INDEX` (`llamaindex`), `MISTRALAI` (`mistralai`), `PYDANTIC_AI` (`pydantic_ai_slim`), `QDRANTDB` (`qdrant`) and `WEAVIATEDB` (`weaviate`). The `netra.instrumentation.name` attribute, `root_instruments` filtering and `cost_excluded_instruments` all use this one resolution. **Root spans that were dropped before are now exported**, so these instrumentations can produce traces where they produced none, and their spans now carry `netra.instrumentation.name`.

## [1.3.0] - 2026-11-24

### Added

- **OpenAI Decisions API instrumentation** - `client.decisions.create` is now traced, sync and async, with one `openai.decision` CLIENT span per call (`llm.request.type: "decision"`). The Decisions API has no streaming mode, so the whole call is one span. The request's `input` is recorded on the span's `input` attribute as a JSON array of `{"role", "content"}` entries: a string input becomes one user message, function and custom tool calls become `assistant` entries holding `{"name", "arguments"}`, and their outputs become `tool` entries, both carrying the `call_id` as `tool_call_id`. The `questions` are appended as the last `user` entry, so they read after the content they are about. The `answers` are recorded on `output` as one `assistant` entry whose content is the answers as a JSON array, in question order. Model, token usage and timing are recorded as for the other OpenAI APIs. Inline base64 images and files are replaced by `[image]` / `[file]` placeholders. **Both attributes always stay within the attribute length limit and stay valid JSON.** The questions may use at most half of `input`, so a long input never pushes them out. Input entries are cut to fit, and whole questions and answers are dropped from the end once the room is used up. Input, questions and answers are caller content, so nothing is recorded when content tracing is off. Only lists and tuples are read, so a one-shot iterator reaches the API intact. Recording never fails the call: an error logs a warning and leaves the attribute unset. On `openai` releases without the Decisions API, the instrumentation is skipped silently.

- **Gemini Decisions API instrumentation** - `client.decisions.create` from `google-genai` is now traced, sync and async (including `with_raw_response`), with one `genai.decision` CLIENT span per call (`gen_ai.system: "Gemini"`, `llm.request.type: "decision"`). The `input` and `output` attributes use the same shape and the same size limits as the OpenAI Decisions capture. Text blocks are recorded as their text. Media blocks (image, audio, video, document) are recorded as JSON with their inline `data` replaced by a placeholder such as `[image]`, keeping `uri` and `mime_type`. Questions and answers are keyed by caller-chosen IDs, so each is recorded with its key as `id`, and answers can still be matched to their questions. The requested model is recorded as both the request and response model, without the `models/` prefix, because the response does not carry one. Token usage is recorded from `total_input_tokens`, `total_output_tokens` plus `total_thought_tokens`, `total_tokens` and `total_cached_tokens`. When the input is blocked, the block reason is recorded as the finish reason. The decisions module is wrapped from a post-import hook rather than imported at `Netra.init()`, because it takes about half a second to import. Processes that never use decisions do not pay that cost, and `google-genai` releases without it are left untouched.

- **TypeSafe (Jev) instrumentation** - `InstrumentSet.TYPESAFE` traces `system_one` calls made through the `typesafe-sdk` client (`>= 0.7.0`), sync and async, including those made by libraries built on it such as `jev` and `jevlang`. The SDK sends requests with `httpx2`, which the HTTPX instrumentation does not see, so these calls had no span before. Each call gets one `typesafe.system_one` CLIENT span (`llm.request.type: "decision"`) covering the call and its retries. The span records the model the call uses (the per-call override, else the client default), the response model and token usage. The state and questions are recorded on `input`, and the answers on `output`, within the attribute length limit and only when content tracing is on. On failure the span records the exception and sets `error.type`. Releases below 0.7.0 return msgspec structs instead of pydantic models, so instrumentation is skipped for them. Enabled by default. Turn it off with `Netra.init(block_instruments={InstrumentSet.TYPESAFE})`.

## [1.2.5] - 2026-11-04

### Changed

- **Problems you have to fix are now logged outside debug mode** - Outside `debug_mode` the `netra` logger is set to `CRITICAL`, so until now every SDK message was hidden, including the ones that say the app is misconfigured. Those messages now go to a separate `netra.notice` logger at `WARNING` or `ERROR` and are logged whether or not `debug_mode` is on. They cover: `NETRA_OTLP_ENDPOINT` not set (spans fall back to the console exporter and Netra API calls are disabled), `NETRA_API_KEY` missing for a Netra endpoint, span batches that were dropped, out-of-range `NETRA_AUDIO_*` settings, `root_instruments=ALL` contradicted by `block_instruments=ALL`, `Netra.init()` called twice, `Netra.get_meter()` called before `init()`, invalid arguments to public methods (`set_session_id`, `set_user_id`, `set_tenant_id`, `update_span_name`, `set_custom_attributes`, `set_custom_event`, `record_exception`, and the dashboard, evaluation, simulation, usage, prompts and models clients), and failed calls to the Netra APIs. Notices propagate to the root logger, so they go through the application's own logging setup. If the application has configured no logging, Python prints them to stderr. To silence them, use `logging.getLogger("netra.notice").setLevel(logging.CRITICAL)`. Everything else the SDK logs is still shown only in debug mode.

### Fixed

- **Missing API key error is logged, and no longer shown when the key is sent as a header** - The missing `NETRA_API_KEY` error was written to stdout with `print()`, so it could not be routed or silenced. It is now an `ERROR` notice. It was also shown when the key was already passed as an `x-api-key` header through `headers` or `NETRA_HEADERS`. Such a header now counts as a key; the header name is matched case-insensitively.

- **Each dropped span batch is reported once, including batches that got no response** - A batch that got no HTTP response (connection refused, DNS, TLS, timeout) was left to `OTLPSpanExporter` to log. Depending on the `opentelemetry-exporter-otlp-proto-http` version, it logged its own error or let the exception propagate. In debug mode, a rejected batch was also reported twice: once by OpenTelemetry and once by Netra. `TrialAwareOTLPExporter` now logs one notice per dropped batch, after `OTLPSpanExporter` has finished retrying. The notice gives the backend's final response or the request error (`Span export failed: <error>. Dropped a batch of N spans.`). While Netra is exporting, `OTLPSpanExporter`'s own `ERROR` record for that batch is filtered out. Its retry warnings are kept, and errors from exporters the application runs itself are still logged.

## [1.2.4] - 2026-11-02

### Fixed

- **Agno `continue_run` / `acontinue_run` with `stream=True` work when traced** - The Agno instrumentation wrapped `Agent.continue_run` and `Agent.acontinue_run` as non-streaming calls. That was wrong, because `continue_run` streams the same way `run` does: with `stream=True` it returns an iterator of events. So `async for` over a traced `acontinue_run(stream=True)` failed. Both methods are now wrapped exactly like `run` / `arun`, so streaming and non-streaming calls are handled the same way they are for `run`. The span name is still `AGENT_CONTINUE_RUN_SPAN`.

- **Rejected span batches now log what the backend said** - When the Netra backend rejected an OTLP export, the batch was dropped and nothing was logged. `TrialAwareOTLPExporter` now logs one warning per rejected batch. It is written after `OTLPSpanExporter` has finished its own retries (408 and 5xx), so it shows only the final response. The warning gives the HTTP status and reason, the backend's `error.message` (a list of validation messages is joined with `; `), and the number of spans and bytes dropped. If the body is not JSON, the first 200 characters are shown instead. For a `413 Payload Too Large`, the warning adds a hint to lower `OTEL_BSP_MAX_EXPORT_BATCH_SIZE` or shrink large attributes such as prompts and completions. The format is the same as in `netra-sdk-js`. **You only see this warning in debug mode**, because outside it the `netra` logger is set to `CRITICAL`. Some failures have no HTTP response, such as a connection error or a timeout. These are not logged here, because `OTLPSpanExporter` already logs them. If a retry gets no response, the earlier attempt's response is discarded, so a 503 followed by a timeout is not reported as the 503. The last response is kept per thread and cleared when `export()` returns, so the serialized batch it references is not kept in memory after the export.

## [1.2.3] - 2026-10-27

First stable release of the 1.2.3 line. It contains the OpenAI Codex instrumentation that shipped in `1.2.3b1`, plus two additions to the OpenAI instrumentation that landed after it.

### Added

- **OpenAI Codex instrumentation** - `InstrumentSet.CODEX` traces agents built with the `openai-codex` Python SDK (`>= 0.162.0`), sync and async. Each turn gets a `codex.turn` span with the turn's input, final answer and model settings. Under it are generation spans for each model request, with token usage, and tool spans for shell commands, file changes, MCP and dynamic tool calls, web searches and sub-agents. Codex's own internal spans appear under the same trace. Enabled by default. Turn it off with `Netra.init(block_instruments={InstrumentSet.CODEX})`.

- **OpenAI instrumentation records cache-write tokens split by TTL** - For GPT-5.6 and later, OpenAI splits cache writes by how long the cache entry lives, and bills each tier at a different rate. When the usage details (`prompt_tokens_details` for Chat Completions, `input_tokens_details` for the Responses API) include a `cache_write_tokens_details` breakdown, its `ttl_30m_tokens` and `ttl_12h_tokens` are recorded on the LLM span as `gen_ai.usage.cache_creation_input_tokens_30m` and `gen_ai.usage.cache_creation_input_tokens_12h`. This applies to every call path that records response usage, both streaming and non-streaming. The total is still recorded as `gen_ai.usage.cache_creation_input_tokens`. A tier with a count of `0` is recorded. A missing tier is left unset, and a breakdown that is not a dict is ignored. If recording the split fails, a warning is logged and the response is returned as normal.

- **OpenAI instrumentation records tool definitions and `tool_choice`** - The tools declared on a Chat Completions or Responses API request are recorded on the LLM span as one JSON array under `gen_ai.request.tools`. Each entry is `{"type", "name", "description", "parameters"}`, and `description` and `parameters` are left out when the tool does not have them. Both the Chat Completions shape (fields nested under `function` or `custom`) and the flat Responses API shape are handled, and tools passed as SDK model objects are converted to dicts. Built-in tools such as `web_search_preview`, `file_search` and `mcp` have no schema, so their entry is just `{"type"}`. Tools without a `type` are skipped, and if none remain the attribute is not set. `tool_choice` is recorded as `llm.request.tool_choice`: a string as given, a dict as JSON. **Recording tools never fails the request.** A schema value that cannot be encoded as JSON is written as its `str()`, and any other error logs a warning and leaves the attribute unset. A request with no `tools` or `tool_choice` produces the same span as before.

## [1.2.2] - 2026-10-14

### Fixed

- **Session baggage is now host-gated for every outbound injector, not just Netra's own HTTP wrappers** - Netra stores the session identity (`session_id`, `user_id`, `tenant_id` and custom session keys) as W3C baggage. Previously only Netra's httpx, requests and aiohttp wrappers stripped the `baggage` header for hosts outside `NETRA_PROPAGATE_BAGGAGE_HOSTS`; the upstream OpenTelemetry `urllib`, `urllib3` and `aiohttp_client` instrumentors, and any user code calling `inject()`, still sent it everywhere. `Netra.init()` now wraps the global propagator in a `HostGatedPropagator`, so every `inject` removes baggage unless the destination is known and allowlisted. Trace context (`traceparent`/`tracestate`) is always propagated. The upstream instrumentors get request hooks that register the destination URL just before they inject. When `urllib` or `aiohttp` follows a redirect to a host that is not allowlisted, the `baggage` header is stripped from the next hop. Subprocess environments always receive baggage. The allowlist stays fail-closed: with no hosts configured, or no known destination (gRPC, message brokers, botocore), baggage goes to nobody.

## [1.2.1] - 2026-10-06

### Added

- **OpenAI instrumentation records the cost a provider reports in `usage.cost`** - Some OpenAI-compatible providers, OpenRouter among them, return the cost of a call in the response's `usage.cost` field. The OpenAI instrumentation now records it on the LLM span as a single `netra.usage` entry with `usage_type: "total"`, holding the response's `model` and `cost_in_usd`. This applies to every call path that records response usage, both streaming and non-streaming. The entry has no `units_used`, because token counts are already on the span as `gen_ai.usage.*`. OpenRouter reports cost in credits, and one credit is one US dollar. For BYOK calls (`usage.is_byok` is `true`), `cost` is only OpenRouter's fee, so `cost_details.upstream_inference_cost` is added to it to give the actual spend. **If the cost is missing or invalid, nothing is recorded** and the backend prices the span from its token counts as before. The same applies to a BYOK call with no valid upstream cost, because recording the fee alone would under-report spend. A valid cost is a finite, non-negative number. Booleans, negative values, `NaN` and infinity are rejected. A response that carries no `usage.cost` produces exactly the same span as before.

### Fixed

- **`set_root_output_stream` now records output when the consumer stops iterating early** - The root output used to be written only when the stream raised `StopIteration`. A consumer that hit `break` or called `.close()` left the root span without `netra.user.output`, or with only part of the output when the inner stream was a Netra-instrumented wrapper that had not finalized yet. Iteration now runs through an internal generator whose `finally` block commits the output whenever iteration ends: on exhaustion, on `break`, or on an explicit close. Before the output is read, the inner stream is finalized. A generator is closed, and a Netra instrumentation wrapper has its `_finalize()` or `_finalize_span()` called. This only happens if the inner stream has not already produced its output, so an inner span is never ended twice. If the root span has already ended when the output arrives, a warning is logged and the output is dropped.

  **On async streams, an early `break` in a long-lived event loop can still lose the output.** Python does not close an abandoned async generator straight away. asyncio schedules `aclose()` for a later loop iteration, and if the root span ends first, the output is dropped. Exhausting the stream, calling `aclose()`, and `asyncio.run()` are not affected. In other cases, use `async with Netra.set_root_output_stream(stream) as wrapped:`, which commits the output when the block exits.

- **`set_root_output_stream` now records re-iterable values straight away instead of wrapping them** - A `list`, `tuple`, `str`, `dict` or another object that has `__iter__` but no `__next__` is not a stream. Only single-pass iterators (objects with `__next__` or `__anext__`) and Netra-instrumented stream wrappers are wrapped now. For any other iterable, the value is written to the root span as soon as `set_root_output_stream` is called. The original object is returned unchanged, and a warning recommends `Netra.set_root_output()` for values that are already fully built.

### Changed

- **`stream_utils` no longer imports from the rest of Netra** - `wrap_stream_for_root_output(stream, commit_fn)` now takes a callback in place of the root span. `SessionManager` creates that callback, and it serializes the output and sets it on the root span. This removes the circular import between `netra.instrumentation.capture.stream_utils` and `netra.session_manager`. These are internal modules, and `Netra.set_root_output_stream()` is unaffected.

## [1.2.0] - 2026-09-29

### Added

- **`update_span_name` renames the active span after it has started** - `Netra.update_span_name(name)` renames the currently active span, and `SpanWrapper.update_span_name(new_name)` renames the span a `Netra.start_span(...)` block holds (it returns the wrapper, so calls chain). This is for spans opened under a placeholder, such as an ID, whose readable name is only known later. If the span belongs to an entity (opened by `@workflow`, `@agent`, `@task` or `@span`, or by `start_span` with `SpanType.AGENT` or `SpanType.TOOL`), its `netra.<entity>.name` attribute changes too, and child spans started after the rename inherit the new name. This holds across asyncio tasks and worker threads that share the entity's context. **Child spans that already started keep the old name**, because entity names are stamped when a span starts. Only the active span is renamed, so calling it inside a child span leaves the enclosing agent unchanged. With no active span, or a name that is empty or not a string, the call logs a warning and does nothing. On a `SpanWrapper` that has not been entered yet, it just sets the name the span will start with.

### Security

- **Session identity no longer leaks to third-party hosts through the `baggage` header** - Netra stores `session_id`, `user_id`, `tenant_id` and custom session keys as W3C baggage. The global OpenTelemetry propagator writes baggage into a `baggage:` header on every outbound request, so Netra's `httpx` and `requests` instrumentations were sending those identifiers to every host called, LLM providers included. Both now remove the `baggage` header unless the destination host is on an allowlist. Trace context (`traceparent` / `tracestate`) is still sent everywhere.

  **Baggage is now sent to no host by default.** Services that read session identity from incoming baggage stop receiving it until their hosts are added to `NETRA_PROPAGATE_BAGGAGE_HOSTS`. This is a comma-separated list, case-insensitive, and a leading dot is ignored. An entry matches the host itself and its subdomains: `mycorp.net` matches `api.mycorp.net` but not `notmycorp.net`. The variable can only be set in the environment (there is no `Netra.init()` parameter) and is read when `Netra.init()` builds the config. The whole header is gated, so a `baggage` header your code sets on a request itself is also removed for hosts that are not on the list.

  Only the `httpx` and `requests` instrumentations are covered. Requests made through `aiohttp`, `urllib`, `urllib3` or `grpc`, and the trace context passed to child processes through the environment, still carry baggage as before.

## [1.1.0] - 2026-09-25

First stable release of the 1.1.0 line. Everything below shipped across `1.1.0b1`–`1.1.0b4`,
plus the changes that landed after `1.1.0b4`: `NETRA_REDACT_HEADERS`, redaction of upstream
header attributes, the generator-exit and non-recording-span fixes, and the `json-repair`
security fix under **Security**.

### Added

- **LiveKit voice-agent instrumentation** - `InstrumentSet.LIVEKIT` traces `livekit-agents` sessions, normalizing LiveKit's `lk.*` span tree into Netra's shape: a `livekit-call` root holding `agent_session`, then `user_turn` / `agent_turn` per exchange with the `llm_node`, `stt_node` and `tts_node` spans beneath. Enabled by default, and applied when `livekit.agents` is first imported. `agent_turn` spans are typed as agents and stamped with `netra.agent.name`; `llm_node` spans are typed as generations. LiveKit is also in the default root allow-list, since `agent_session` is the root of every voice trace — removing it peels the whole voice tree and leaves the provider spans underneath as orphaned roots.

- **Call audio capture for LiveKit sessions** - Both speakers' audio is batched and streamed to Netra's audio ingest endpoint alongside the trace, each chunk correlated to the span it belongs to by parent span ID. **This is on by default**: the endpoint resolves to `<otlp_endpoint>/v1/audio/chunk` whenever an auth credential (`x-api-key` or `Authorization`) is configured, so an existing LiveKit deployment that upgrades will begin sending call audio. Capture is all of a call's audio or none of it, never one speaker. Settings are environment-only, with no `Netra.init()` parameter: `NETRA_AUDIO_ENDPOINT` overrides the URL, and `NETRA_AUDIO_BATCH_BYTES` (32768), `NETRA_AUDIO_BATCH_INTERVAL_MS` (1000), `NETRA_AUDIO_BUFFER_BYTES` (2097152) and `NETRA_AUDIO_MAX_REQUEST_BYTES` (262144) tune batching; out-of-range values log a warning and fall back to the default. There is no separate audio toggle — capture is part of the LiveKit instrumentation, so `Netra.init(block_instruments={InstrumentSet.LIVEKIT})` is what turns it off. The SDK logs at INFO whether capture resolved ON or OFF, and warns when an endpoint resolves but no credential is present (capture stays off).

- **Audio duration and token usage on LiveKit spans** - Voice spans now carry `gen_ai.audio.duration` alongside `gen_ai.usage.prompt_tokens` and `gen_ai.usage.completion_tokens`, so audio-billed turns report usage the same way text turns do.

- **`get_session_details` accepts an optional time window** - `Netra.dashboard.get_session_details(session_id, start_time=..., end_time=...)` now takes two optional ISO 8601 UTC timestamps and forwards them to the session details endpoint as `startTime` / `endTime` query parameters. Each bound is independent: `start_time` alone leaves the window open-ended on the right, `end_time` alone open-ended on the left, and omitting both is exactly the previous behavior — the request is byte-identical to before, down to the absence of a query string. **The response shape is unchanged** (`{"sessionId": ..., "traces": [...]}`, each trace carrying the same `tokens`, `cost`, `models` and `toolCalls` keys), so existing callers need no changes.

  Timestamps must carry milliseconds and a `Z` suffix (`2026-09-01T00:00:00.000Z`). The backend rejects any other shape with a 400, which the SDK logs and surfaces as `None`, matching how every other dashboard utility reports a failed request. Note that `datetime.isoformat()` does not produce this format.

  The window filters individual spans before they are aggregated per trace, so a trace straddling a bound is returned with its tokens, cost, latency, models and tool calls computed from its in-window spans only, rather than being dropped.

  **Requires a backend carrying the matching change.** An older backend ignores the two parameters rather than rejecting them, so a windowed call against one silently returns the whole session. Separately, on an updated backend the endpoint now validates its query string, so an unrecognized query parameter — something no SDK version sends — returns a 400 where it was previously ignored.

- **Opt-in TTL caching for `Netra.prompts.get_prompt`** - `get_prompt(name, label, use_cache=..., cache_ttl=...)` can now serve a prompt version from a process-local in-memory cache instead of calling the backend. **It is off by default** (`use_cache=False`), so a call that does not name it is byte-identical to before — same request, same return value. With `use_cache=True` the entry is keyed on name *and* label, so `production` and `staging` of the same prompt never share a slot. The default lifetime is `PROMPT_CACHE_TTL_SECONDS` (60 s); `cache_ttl` overrides it for that call only, and a value of zero or less stores nothing rather than caching forever. Only a successful lookup is cached — `None` and `{}` are what the client returns for a failed or missing prompt, and neither is stored, so an outage cannot pin a hole in the cache for a full TTL.

  Entries expire against a monotonic clock, so a system clock adjustment cannot extend or collapse a TTL. The cache is per-process and per-initialized SDK, never shared between processes, so a prompt edited in the dashboard can still be served from an older revision by any worker whose entry has not yet expired — the TTL is the staleness bound. `Netra.prompts.clear_cache()` drops every entry, and `Netra.shutdown()` now clears it too.

- **Opt-in TTL caching for `Netra.models.get_model_pricing`** - `get_model_pricing(name=None, use_cache=..., cache_ttl=...)` takes the same two parameters and is likewise **off by default**. The key covers the `name` filter, with unfiltered calls under their own key, so a filtered and an unfiltered call do not serve each other's results. The default lifetime is `MODEL_PRICING_CACHE_TTL_SECONDS` (300 s) — longer than prompts, since pricing tables move rarely — again overridable per call via `cache_ttl` and skipped entirely for a non-positive value. What is cached is the unwrapped `data` list, matching what the method returns; the client's failure sentinel and a response whose `data` is not a list both return early without writing, so only a well-formed response is stored.

  **A cache hit returns the same list and dicts as the previous hit, not a copy.** Mutating a returned entry — sorting it in place, editing a price — corrupts what every later caller sees until the TTL elapses; copy before mutating. `Netra.models.clear_cache()` drops every entry, and `Netra.shutdown()` clears it too.

- **`NETRA_REDACT_HEADERS` extends the set of redacted HTTP headers** - A comma-separated list of header names (case-insensitive, surrounding whitespace ignored) merged with the built-in set: `authorization`, `cookie`, `set-cookie`, `x-api-key`, `api-key`, `x-auth-token` and `proxy-authorization`. The merged set applies both to Netra's own HTTP header capture and to the header attributes recorded by upstream OTel instrumentations (see **Security**). The variable can only be set in the environment; there is no `Netra.init()` parameter. It is read when `Netra.init()` builds the config, so the list cannot be changed after initialization, and it can only add headers, never remove a built-in one.

### Changed

- **`init_instrumentations()` no longer takes `base64_image_uploader`** - Netra hosts no image store, so the only call site had always passed `None` through four layers to reach traceloop, where the parameter is typed as required and mistyped besides (three arguments here, four in traceloop). It is now passed as `None` at the traceloop boundary and gone from the SDK's own signature. Internal helper; `Netra.init()` is unaffected.

- **A named instrumentation with no instrumentor now warns instead of logging at debug** - `Netra.init(instruments={InstrumentSet.PYRAMID})` is a no-op — no Pyramid instrumentor ships with the SDK — and said so only at `DEBUG`. Naming one explicitly now logs a warning. An `InstrumentSet.ALL` expansion still logs at debug, since it sweeps in six such members every time.

- **`netra.instrumentation.lazy` is now `netra.instrumentation.wiring.deferral`**, matching the noun-per-module naming of its siblings, which moved alongside it into `netra.instrumentation.wiring` (`selection`, `registry`, `activation`, `triggers`). Internal modules.

- **`netra.instrumentation` is now four subpackages rather than a flat directory** - the 25 per-library instrumentors moved to `netra.instrumentation.libraries.<library>`, `http_body` split into `netra.instrumentation.capture` (`bounded_capture`, `stream_formats`, `stream_utils`) and `netra.instrumentation.http` (`headers`, `body`), and `utils` became `span_utils` so it no longer reads as a sibling of `opentelemetry.instrumentation.utils` at import sites. `netra.instrumentation.instruments` is unchanged and remains the public path for `InstrumentSet`; the exported OpenTelemetry scope name of every instrumentor is unchanged too, now pinned in a `_TRACER_NAME` constant rather than derived from `__name__`, with a test that fails if one drifts. All internal modules.

- **`netra.utils.TRUNCATION_MARKER_KEY` now lives in `netra.instrumentation.capture.bounded_capture`**, next to the code that stamps it. Still importable from `netra.utils`, and the marker string itself is unchanged.

### Fixed

- **`requests` spans no longer lose their whole `output` attribute on an empty streaming response** - a `stream=True` response whose body carried no bytes left `requests` with nothing to replay, and reading the body back to record it raised `RuntimeError` instead of returning empty. That took the status code and headers down with the body, so an empty SSE stream or a bodiless chunked response produced a span with no `output` at all. The body state is now checked rather than the read attempted.

- **`httpx` and `requests` now agree on the shape of a bodiless stream** - `httpx` recorded `"body": ""` where `requests` omitted the key, for the same response. Both now omit it, matching the non-streaming path: a stream that yielded nothing is bodiless, not a body that happens to be empty.

- **`CustomInstruments`, `InstrumentSet` and `DEFAULT_INSTRUMENTS` are importable from `netra.instrumentation` again** - all three were reachable as `from netra.instrumentation import ...` before activation was split out of that module in 1.0.1b1, and the split dropped them without intending to. Re-exported. The supported public path remains `from netra import NetraInstruments`.

- **Session attributes now fall back to a span's declared parent context** - `SessionSpanProcessor` read `session_id`, `user_id`, `tenant_id` and custom keys from the ambient context only. A span started with an explicit `context=` is not created *inside* that context — the SDK fires `on_start` before making it current — so the ambient context belongs to whichever task happened to create the span and may carry no session baggage at all. LiveKit does exactly this, parenting every `agent_turn` onto a context snapshotted when the session started, so a turn triggered from outside the session's task tree was the one span in the trace missing `netra.session_id`. Each key now falls back to the parent context, ambient-first, so the fallback can only supply a value that was missing and never overrides one a later `Netra.set_session_id()` resolved.

- **Two instrumentations were listed twice in the trigger table** - `ASYNCIO` and `SQLITE3` each had a duplicate row in `INSTRUMENT_TRIGGERS`. The duplicated values were identical so nothing was mistriggered, but the later row silently wins, and pyflakes' `F601` only fires when repeated keys have *different* values — so an edit to either copy would have been dropped without warning. Deduplicated, with a test that parses the source to catch a recurrence.

- **LiveKit user-speech onset is no longer missing from call audio** - VAD opens the `user_speaking` span ~200–300 ms after the caller actually starts talking, so frames that arrived in that window were tagged as noise (or dropped) because no speaking span was active yet. User frames captured while no `user_speaking` span is open are now held in a short pre-speech buffer (~500 ms / ~26 KB at the livekit-agents default rate). When the span opens, the buffer is split at LiveKit's VAD-backdated `start_time`: frames at or after that onset are attributed to the speaking span; earlier frames stay noise. Frames older than the window flush as noise so long silence between turns still records. The audio coordinator is also registered before `sender.start()` yields to the event loop, so speaking spans created during that await are visible and not mis-tagged as noise.

- **Mid-speech hangups no longer orphan `user_speaking` under a missing `user_turn`** - When the caller hangs up mid-utterance, LiveKit's `_aclose_impl` can end `user_speaking` without ending its parent `user_turn` (the turn never reached end-of-utterance). An unended span is never queued by `BatchSpanProcessor`, so the backend received `user_speaking` with a `parent_id` that resolved to nothing. After LiveKit's close path returns, the SDK now ends any still-recording `user_turn` for that call and stamps `netra.turn.interrupted_by_session_close`. Streaming `user_input_transcribed` events are buffered for the open turn (finals append, interims overlay, matching LiveKit's own accumulation) and stamped as `lk.user_transcript` on that forced end — LiveKit only writes that attribute when EOU commits the turn, so a mid-speech hangup previously exported the turn with no words even though the LiveKit UI had already shown them. `lk.pii.user_transcript` is also accepted in the conversation map so older and newer `livekit-agents` agree.

- **Closing a generator early no longer marks its span as an error** - When a generator paused at a `yield` inside `with Netra.start_span(...)` is closed with `.close()`, or garbage-collected before it is exhausted, Python raises `GeneratorExit` at the `yield`. `SpanWrapper` recorded that as an exception, so a consumer that simply stopped iterating produced an errored span. `GeneratorExit` is now treated as normal completion. `StopIteration` and `StopAsyncIteration` are still recorded as errors: a `for` loop consumes them internally, so one reaching the span means a manual `next()` call went wrong.

- **Decorators skip attribute capture on non-recording spans, and bound the cost of serializing binary values** - `@workflow`, `@agent`, `@task` and `@span` now return early when the span is not recording (sampled out, for example), instead of serializing arguments and return values that would be discarded. Bytes-like values (`bytes`, `bytearray`, `memoryview`) are sliced to the 1000-character attribute limit *before* they are decoded, so a 30 MB payload no longer builds a ~120 MB string only to truncate it, and JSON serialization of lists and dicts stops once it reaches the limit. **Bytes are now decoded as UTF-8 rather than passed through `str()`**: a `b"hello"` argument is recorded as `hello` where it was previously `b'hello'`. Bytes that are not valid UTF-8 are recorded as an empty string (as `null` inside a list or dict) and a warning is logged, matching OTel's own attribute cleaning.

### Removed

- **`TRACELOOP_INSTRUMENTS_REPLACED_BY_NETRA`** - the set could never match anything: eight of its twelve names belong to `InstrumentSet` members tagged `_Origin.CUSTOM` (which never reach traceloop selection) and the other four name no member at all. The invariant it was meant to protect — that Netra's own instrumentations are never also delegated to traceloop — is enforced by `_Origin` and covered by `test_every_registered_instrumentor_belongs_to_the_custom_family`.

### Security

- **Sensitive headers recorded by upstream OTel instrumentations are now redacted** - When header capture is turned on for an upstream OpenTelemetry HTTP instrumentation, it records headers as `http.request.header.*` / `http.response.header.*` span attributes. Netra's header redaction only covered its own HTTP capture, so these attributes were exported exactly as recorded, including `Authorization`, `Cookie` and API-key values. `InstrumentationSpanProcessor` now replaces them with `[REDACTED]` in `on_end`, before the exporting processor runs. It matches both the built-in set and any names added through `NETRA_REDACT_HEADERS`, allowing for the upstream key format (`x-api-key` is recorded as `http.request.header.x_api_key`). Header attributes that are not on the list are left unchanged.

- **Raised the `json-repair` floor to `0.60.1`** ([GHSA-xf7x-x43h-rpqh](https://github.com/advisories/GHSA-xf7x-x43h-rpqh), CVSS 7.5) - versions below `0.60.1` resolve a circular `$ref` in a caller-supplied JSON Schema by following it in an unbounded loop, pinning CPU indefinitely. The dependency constraint was already a range (`>=0.44.1,<1.0.0`) rather than a hard pin, but the floor still allowed the vulnerable release to resolve, and it's what the currently published PyPI release hard-pins. `netra-sdk`'s only call site (`netra/utils.py::truncate_and_repair_json`) calls `repair_json(json_str)` without a `schema` argument, so this specific loop was never reachable through the SDK itself — this closes the dependency-scanner alert and removes the exposure for any consumer that might add schema-based repair later. No behavior change otherwise; `repair_json`'s signature is backward compatible for the arguments the SDK passes.

## [1.0.1] - 2026-09-01

First stable release of the 1.0.1 line. Everything in it shipped in `1.0.1b1` and
`1.0.1b2` — see those sections below for the full detail — plus one fix that had no
entry of its own:

### Fixed

- **`import netra` no longer fails on Python 3.11** - `InstrumentorSpec.constructor_kwargs`
  defaulted to a shared `mappingproxy` via `field(default=...)`. Python 3.11 changed the
  `dataclasses` default check to reject any default whose type is unhashable, and
  `mappingproxy` only became hashable in 3.12 — so on 3.11, and only on 3.11, building the
  instrumentor registry raised `ValueError: mutable default <class 'mappingproxy'>` at import
  time. The default is now supplied by a factory. 3.10 and 3.12+ were never affected.

## [1.0.1b2] - 2026-08-27

### Fixed

- **Root spans from instrumentations outside `root_instruments` are now dropped even when they have no children** - Standalone spans from non-root instrumentations — a bare `redis` command, `requests` call or `sqlalchemy` query that is its own trace root — leaked to the backend as root traces. The leak was intermittent: whether such a span was filtered depended on what else happened to share its export batch.

  The cause was where the candidacy marker lived. `RootInstrumentFilterProcessor` marked a root-block candidate by setting an instance attribute on the live span at `on_start`, but `Span.end()` hands span processors a fresh `ReadableSpan` built from a fixed field list, so the marker never reached the export batch. `FilteringSpanExporter` then found no in-batch candidate and fell back to the cross-batch candidate registry, which it consults only when some batch span's *parent* is a registered candidate — and a blocked root with no children in the batch is nobody's parent, so it matched nothing and was exported. The marker is now re-stamped at `on_end`, on the copy the exporter actually reads.

  Traces that were already being filtered correctly are unaffected, but anyone relying on the default `root_instruments` will see these standalone spans stop arriving. If the marker can ever no longer be stamped, the SDK now logs a warning instead of silently exporting every span.

## [1.0.1b1] - 2026-08-25

### Performance

- **Instrumentations are applied when their library is first imported, not during `Netra.init()`** - Each enabled instrumentation now registers a post-import hook (via `wrapt`, already a transitive dependency) instead of being applied up front. Applying an instrumentation means importing the library it patches, so `Netra.init()` previously paid for every LLM library present in the environment whether or not the process used any of them — around 3 s in a typical LLM venv. An instrumentation is now applied at the moment its target library is first imported, and never if that library is never imported. wrapt fires a hook immediately and synchronously when the module is already loaded, so this holds whether the client imports their library before or after `Netra.init()`.

  Total instrumentation work is strictly lower, but its position changes: the first `import openai` in a process that uses OpenAI becomes correspondingly slower. Objects a library builds during its own module execution keep unpatched bound methods — a limitation that already applied to any client importing their library before `Netra.init()`, now on the common path rather than the rare one.

### Fixed

- **Blocking one traceloop instrumentation no longer enables every other one** - `Netra.init(instruments={InstrumentSet.OPENAI}, block_instruments={InstrumentSet.ANTHROPIC})` previously enabled langchain, bedrock, vertexai and every other installed traceloop instrumentation. Selection inherited traceloop's "an empty instrument list means all of them" rule, and a request naming only Netra-backed instrumentations partitioned to an empty traceloop list — so adding a block list flipped the request into its opposite. A request now enables exactly what it names, minus what it blocks. This was also the only code path that imported `traceloop-sdk` during `Netra.init()`; selection is now free of it on every path.

- **Instrumentations gated on a module name rather than a distribution now apply** - `ASYNCIO`, `AWS_LAMBDA`, `LOGGING` and `SQLITE3` were gated on `asyncio`, `aws_lambda`, `logging` and `sqlite3`. Those are import names, not installed distributions, so the gate never matched and requesting one of these instrumentations was a silent no-op. They are now ungated, matching `THREADING` and `URLLIB`. Distribution gates are additionally matched per PEP 503, so a gate spelled with an underscore matches a distribution published with a hyphen — this revives `AIO_PIKA` (`aio_pika`) and `CEREBRAS` (`cerebras_cloud_sdk`), which had the same problem.

  **`CEREBRAS` is in `DEFAULT_INSTRUMENTS`.** Every other instrumentation named above is opt-in, but Cerebras is enabled by default, and its gate has never matched — `cerebras-cloud-sdk` is published with hyphens and the old check compared lower-cased names only. Any process on default configuration with the Cerebras SDK installed will run `NetraCerebrasInstrumentor` for the first time on upgrade. The remaining instrumentations here affect only callers who asked for them explicitly or passed `InstrumentSet.ALL`.

- **`AIOHTTP` is now actually instrumented when requested** - the instrumentor existed but was never reachable from the dispatch chain, so enabling `InstrumentSet.AIOHTTP` did nothing. It is now registered against `AioHttpClientInstrumentor`. Not in `DEFAULT_INSTRUMENTS`.

- **Concurrent instrumentation no longer corrupts `sys.stdout`/`sys.stderr`** - traceloop's "no valid instruments set" warning is suppressed by swapping the process streams. With activation deferred into the client's own `import`, two libraries first imported on two threads could interleave that swap and leave `sys.stdout` pointing at a discarded buffer for the rest of the process, silently swallowing every later `print` and traceback. Suppression is now depth-counted, so the last thread out restores the real streams whatever order they arrive in.

- **`InstrumentSet.PYRAMID`** no longer claims a trigger module; no Pyramid instrumentor ships with the SDK, so the entry implied support that did not exist.

- **`import netra` no longer imports `traceloop-sdk`** - `traceloop.sdk` costs ~620 ms to import (it pulls in pandas, numpy and aiohttp) and was reached from module scope in `netra/instrumentation/`, so every `import netra` paid it — including in processes that never call `Netra.init()`. Every traceloop symbol is now imported inside the function that needs it, and traceloop is loaded only when a traceloop-backed instrumentation actually activates. Measured: `import netra` 463 ms / 1033 modules to 275 ms / 760 modules.

### Breaking changes

- **The per-library `init_*_instrumentation()` helpers were removed from `netra.instrumentation`** - The ~60 functions of the form `init_openai_instrumentation()`, `init_redis_instrumentation()`, and so on have been replaced by a declarative table (`netra.instrumentation.registry.CUSTOM_INSTRUMENTORS`) that a single generic activator applies. They were an internal dispatch mechanism with no callers outside the package, and the set of instrumentations enabled by `Netra.init()` is unchanged. Code calling one directly should pass the corresponding `InstrumentSet` member to `Netra.init(instruments=...)` instead. `CustomInstruments` is retained but no longer keys anything inside the SDK; activation is keyed on `InstrumentSet`.

- **`InstrumentSet.<member>.origin` changed type** - `origin` was the enum *class* backing the member (`CustomInstruments` or `traceloop.sdk.Instruments`) and is now a member of the internal `_Origin` enum (`_Origin.CUSTOM` / `_Origin.TRACELOOP`). Tagging members with `traceloop.sdk.Instruments` forced the traceloop import onto every `import netra`. Code comparing `instrument.origin == CustomInstruments` must compare against `_Origin.CUSTOM` instead. `InstrumentSet` values, names and membership are unchanged.

## [1.0.0] - 2026-08-23

### Breaking changes

- **Remove `enable_root_span` configuration** - The `enable_root_span` option and the `NETRA_ENABLE_ROOT_SPAN` environment variable have been removed from `Netra.init()`. Netra no longer creates a long-lived process root span at initialization. Passing `enable_root_span` to `Netra.init()` is now a `TypeError`; remove the argument and the environment variable from your setup.

- **`create_dataset` parameter order changed** - `Netra.evaluation.create_dataset()` now takes `(name, dataset_type=DatasetType.TEXT, turn_type=TurnType.SINGLE, tags=None)`; `tags` moved from the second positional parameter to last. Positional calls such as `create_dataset("my-set", ["tag"])` now bind the tag list to `dataset_type` and must be updated to keyword form (`create_dataset("my-set", tags=["tag"])`). Keyword callers are unaffected.

### Features

- **Add `dataset_type` to the dataset creation utility** - `Netra.evaluation.create_dataset()` accepts a new `dataset_type` argument backed by the `DatasetType` enum (`TEXT`, `IMAGE`), exported from `netra.evaluation`, and forwards it to the backend. Defaults to `DatasetType.TEXT`, matching the previous behavior.

- **Propagate trace context across thread boundaries** - `InstrumentSet.THREADING` is now enabled by default, so spans created inside `threading.Thread` and `ThreadPoolExecutor` workers attach to the parent workflow trace instead of starting independent root traces. `SessionManager` span bookkeeping moved from shared mutable state to thread-isolated `ContextVar`s with copy-on-write updates, and entity frames are tracked through OTel context values rather than `attach`/`detach` token pairs, which required strict LIFO ordering that parallel workers cannot guarantee.

- **Label evaluation/simulation traces on the root span** - Root spans produced by evaluation test runs (`Netra.evaluation`) and simulation runs (`Netra.simulation`) now carry a `netra.trace.origin` attribute set to `evaluation`, letting the backend and frontend distinguish these traces from normal workflow invocations.

- **Add `escaped` flag to `record_exception`** - `Netra.record_exception(exception, attributes=..., escaped=...)` now forwards the OpenTelemetry `escaped` flag to the underlying span event, so callers can mark whether the exception escaped the instrumented scope. Defaults to `False`, preserving existing behavior.

- **Map `db.statement` to span input for DB instrumentations** - `SpanIOProcessor` now promotes the `db.statement` attribute (set by PyMySQL and other OTel DB instrumentations) into the canonical `input` attribute when `input` is still empty, so database spans show the SQL query in trace previews instead of blank input. `db.statement` is preserved as an attribute, and `output` is never populated from DB attributes, since query results and bound parameters are user data.

### Fixes

- **Fix `set_session_id` / `set_user_id` / `set_tenant_id` not stamping the active span** — These methods previously only set OTel baggage but did not set the attribute on the span that was active at call time. `SessionManager.set_session_context` now also stamps the currently recording span immediately, so the caller's span carries the identity attribute without relying solely on processor-based propagation.

- **Resolve attribute/conversation truncation limits at init time instead of import time** - `NETRA_ATTRIBUTE_MAX_LEN`, `NETRA_CONVERSATION_CONTENT_MAX_LEN`, and `TRIAL_BLOCK_DURATION_SECONDS` are now resolved when `Netra.init()` builds the config rather than when `netra` is first imported. Overrides applied before `init()` — including a late `load_dotenv()` placed after the `netra` import — are now honored, so import order no longer affects these limits. Invalid values fall back to the defaults (50000/50000/900).

- **Surface backend error messages in HTTP client logs** - Backend API clients (prompts, models, usage, dashboard, evaluation, simulation) now log the backend-provided error message (e.g. `Prompt 'X' not found`) on request failures instead of the raw HTTP exception string, via a shared `extract_error_message` helper in `netra.utils`. This also fixes a latent error in the dashboard and evaluation clients — including the session details endpoint — that could raise while handling a request that failed before a response was received.

- **Centralize session attribute key constants** — Introduced `ATTR_SESSION_ID`, `ATTR_USER_ID`, and `ATTR_TENANT_ID` constants in `session_manager.py` as the single source of truth for span-attribute keys. `SessionSpanProcessor` now imports these instead of constructing keys inline, eliminating duplication and divergence risk.

## [0.1.99] - 2026-08-19

- **Add support to capture cache-write tokens in OpenAI instrumentation** — The OpenAI instrumentor now extracts `cache_write_tokens` from `prompt_tokens_details` (or `input_tokens_details` for the Responses API) and maps it to the `gen_ai.usage.cache_creation_input_tokens` span attribute. This enables accurate cost calculation for new OpenAI models that report cache-write tokens separately, as well as OpenAI-compatible proxies that expose cache-write usage.

- **Add Honcho memory SDK instrumentation** — Added automatic sync, async, and streaming instrumentation for `honcho-ai` (>= 2.0.0), with declarative patching, unified wrappers, dynamic response serialization, OTel GenAI semantic conventions, and centralized instrumentation constants.

## [0.1.98] - 2026-08-03

- **Add `set_root_output_stream` utility for streaming output on root span** - New `Netra.set_root_output_stream(stream)` method that wraps a sync or async iterable so the accumulated output is automatically written to the root span's `netra.user.output` attribute when iteration ends. Works transparently with Netra-instrumented stream wrappers (extracting `_netra_output`) and generic iterables (concatenating chunks). All instrumentation streaming wrappers (OpenAI, Cerebras, Groq, LiteLLM, Google GenAI, Agno) now expose `_netra_stream_wrapper` and `_netra_output` for content extraction.

- **Refactor `SessionManager` input/output methods to use shared `serialize_value` utility** - Extracted a common `serialize_value` helper in `netra/utils.py` that serializes a value to a JSON string (for dicts/lists) or plain string, capped at `Config.ATTRIBUTE_MAX_LEN`. `set_input`, `set_output`, `set_root_input`, and `set_root_output` now use this instead of duplicating serialization logic inline.

## [0.1.97] - 2026-08-03

- **Add simulation lifecycle hooks** - Prescript/postscript support for multi-turn simulations via `SimulationHooks` (`before_all`, `before`, `after`, `after_all`). Hooks can return setup context passed into `BaseTask.run`, and the run uses a two-phase initialize / first-turn flow so hooks execute before any LLM spend. `before_all` failure aborts the run as `prescript_failed`; item `before` failure marks only that scenario; `after` / `after_all` failures are logged and do not affect status.

- **Add simulation `before_each` / `after_each` hooks** - Per-item lifecycle hooks that run for every dataset item. Execution order is `before_all` → `before_each` → item-specific `before` → task → item-specific `after` → `after_each` → `after_all`.

- **Use explicit `.description` for simulation hook metadata** - Hook descriptions sent to the backend now come from an explicit `.description` attribute on each hook function (aligned with the TypeScript SDK), instead of reading Python docstrings.

- **Fix OpenAI Responses API stream handling** — `Response API` instrumentation spans now include token usage and completion output when a stream ends due to reaching the token limit (`incomplete` status).

- **Fix Hermes Agent tool call duplication** - Registry tools that pass through both `_run_agent_tool_execution_middleware` and `handle_function_call` no longer produce duplicate spans. The middleware wrapper now claims tool_call_ids in a `_middleware_traced_ids` context var; `handle_function_call_wrapper` checks this set and passes through when the ID is already traced. Also updated result extraction to handle the `_ManagedToolResult` dataclass in addition to legacy tuples.

- **Hide empty user and assistant messages from OpenAI span preview** - OpenAI instrumentation now skips emitting prompt attributes for messages with empty or null content, empty function call entries, and reasoning/reasoning_summary items, keeping span previews clean and only showing meaningful conversation turns.

- **Add title generation instrumentation to Hermes Agent** - New `title_generation_wrapper` traces `agent.title_generator.generate_title` as a `hermes-agent.title_generation` workflow span. Since title generation runs in a daemon thread with no parent context, the wrapper's span becomes the trace root, correctly identifying these traces as title-generation workflows.

- **Add `get_session_details` dashboard wrapper** - New `Netra.dashboard.get_session_details(session_id)` method that calls the public session details endpoint and returns session traces with tokens, cost, models, and tool calls.

- **Add `USER_ID` to `SessionFilterField`** - Session stats and session summary queries can now filter by `user_id`.

- **Fix OpenAI streaming wrapper span lifecycle** - Made `_finalize_span()` idempotent with a `_span_ended` guard, added `close()` and `__del__()` to both sync and async wrappers so spans are properly finalized even on early exit or GC. `AsyncStreamingWrapper` now exposes `aclose()` per the async iterator protocol, with `close()` as an async alias for OpenAI SDK compatibility.

- **Add instrumentation for Hermes Agent** - New monkey-patching based instrumentation for the `hermes-agent` SDK (>= 0.17.0). Captures conversation runs, skill invocations (single, stacked, and bundle), tool executions, function calls, and approval gates as OpenTelemetry spans with full input/output attributes, token usage, and model metadata.

- **Fix span attributes in OpenAI instrumentation** - Assistant completions no longer emit empty entries when the model returns `content: null` alongside tool calls, request messages now correctly handle non-dictionary objects (such as Pydantic ChatCompletionMessage instances) by converting them with model_as_dict() instead of skipping them, and assistant `tool_calls` arrays as well as `tool_call_id` values on tool messages are now captured and serialized as indexed prompt and completion span attributes.

## [0.1.96] - 2026-07-23

- **Reparent children of blocked root instruments instead of dropping the subtree** - When an instrumentation is not allowed to emit root-level spans, its children are now re-parented onto the nearest valid ancestor rather than dropping the entire subtree, so downstream spans are preserved.

- **Add utility to explicitly record exceptions on a span** - New `Netra.record_exception(exception, attributes=...)` utility to attach a caught exception to the currently active span from within an `except` block. It adds a standard OpenTelemetry exception event (type, message, stacktrace), sets the span status to ERROR, and records the `netra.error_message` attribute.


## [0.1.95] - 2026-06-26

- **Added get_all_datasets with tag as optional param** - If tag is provided, we get details of all the datasets with that particular tag attached.

## [0.1.94] - 2026-06-22

- **Introduce synthetic usage spans to fix cost calculation in the Claude Agent SDK** — Create separate spans for each model's usage to provide more accurate cost reporting. If separate spans cannot be created, usage is recorded on the main span as a fallback.


## [0.1.93] - 2026-06-19
- **Fix the bypassing of attribute truncation in Google ADK and Agno instrumentations** - This enables universal truncation of attributes based on the default/env value provided by the user


## [0.1.92] - 2026-06-16
- **Add support for file handling in simulation workflow** - This provides support for passing files in simulation workflow to provide user context


## [0.1.91] - 2026-06-08

- **Expand SDK dependencies to include latest versions** - This provides support for new versions of OTel instrumentations and traceloop


## [0.1.90] - 2026-06-08

- **Add missing dependency of "opentelemetry-instrumentation-pymysql"** - This enables tracing of PyMySQL workflows using Netra


## [0.1.89] - 2026-05-29

- **Support for metadata alias for tokens in Anthropic instrumentation** - Capture various token alias for anthropic instrumentation


## [0.1.88] - 2026-05-20

- **Support for distributed tracing during sub-process invocation** - Auto instrument subprocess module to automatically set current context as traceparent in sub-process environment whenever a new sub-process is created. Update `Netra.init` to automatically activate context from traceparent if traceparent is found in current environment.

- **Add new utility `models` to fetch model pricing from Netra** - Add SDK utility `get_model_pricing` to fetch model details and their pricing from Netra

- **Add timestamp info of Time to First Token (TTFT) in LLM spans** - Add timestamp data of TTFT as a new attribute, `gen_ai.performance.time_to_first_token.timestamp`, in LLM spans from OpenAI, LiteLLM, Google GenAI, Cerebras, Claude Agent, Agno, ADK, and Groq

## [0.1.87] - 2026-05-20

- **Prioritize input and output attributes explicitly set by user over attributes from instrumentation.**
Users can be now overwrite the input and ouput attributes of spans created by instrumentations. The input and output values auto-captured by the instruments will be overwritten by values explicitly passed by users using the exposed utilities.

## [0.1.86] - 2026-05-15

- Modify instrument resolution in traceloop to manual transfer of instruments


## [0.1.85] - 2026-05-15

- Remove duplicate instrumentation from URLLIB3 and COHERE from traceloop

## [0.1.84] - 2026-05-14

- Update agno instrumentation to capture token usage for streaming llm spans
- Cleanup metadata for claude agent sdk spans
- Add time_to_first_token and relative_time_to_first_token for claude agent sdk


## [0.1.83] - 2026-05-04

- Implement custom instrumentation for Agno.


## [0.1.82] - 2026-04-21

- Refine custom ADK instrumentation to produce a cleaner trace hierarchy, include sufficient metadata, and eliminate duplicate spans.


## [0.1.81] - 2026-04-16

- Fix root span attachment issue in tracer provider


## [0.1.80] - 2026-04-16

- Add relative_time_to_first_token attribute on LLM spans
- Add time_to_first_token and relative_time_to_first_token for litellm instrumentation


## [0.1.79] - 2026-04-02

- Added version-safe check for _shutdown attribute in _JsonOTLPMetricExporter for compatability with opentelemetry libraries


## [0.1.78] - 2026-03-31

- Added descriptor based binding of class methods when using decorators.


## [0.1.77] - 2026-03-27

- Added custom-metric utility in SDK
- Added support for custom-metric in dashboard utility


## [0.1.76] - 2026-03-19

- Update block instrument functionality to correctly block Redis and SQLAlchemy
- Remove httpx based check for blocking url


## [0.1.75] - 2026-03-18

- Added custom instrumentation for Claude Agent SDK


## [0.1.74] - 2026-03-13

- Add utility for prompt management


## [0.1.73] - 2026-03-12

- Extended dependency support for opentelemetry and traceloop-sdk
- Added TTFT for Cerebras and Groq instrumentation


## [0.1.72] - 2026-02-24

- Fixed bug in blocking internal request calls

## [0.1.71] - 2026-02-24

- Lock all dependency versions to avoid conflicts

## [0.1.69] - 2026-02-19

- Added support for blocked URL pattern in span blocking utility
- Fixed bug in run item failure reporting when an exception is raised from netra agent

## [0.1.68] - 2026-02-17

- Added support for audio duration & character count metric in dashboard query

## [0.1.67] - 2026-02-06

- Added support for simulation utility to trigger multi-turn simulation

## [0.1.66] - 2026-02-02

- Added Service and Environment filter for session summary and session stats dashboard utilities

## [0.1.65] - 2026-01-27

- Added session summary and session stats dashboard utilities

## [0.1.64] - 2026-01-27

- Added session summary and session stats dashboard utilities

## [0.1.63] - 2026-01-21

- Added support for first token time in OpenAI & Google GenAI instrumentations

## [0.1.62] - 2026-01-19

- Fixed bug in dashboard query models
- Added support for auto evaluation
- Added support for turn-based evaluation

## [0.1.61] - 2026-01-14

- Added dashboard-query utility

## [0.1.60] - 2025-12-22

- Fixed conversation attribute handling to use OTel context first, then fallback to SessionManager spans
- Added backward compatability and bug fixes in ElevenLabs instrumentation
- Added utility for subscription based trace blocking

## [0.1.59] - 2025-12-15

- Added support for Cartesia, ElevenLabs and Deepgram voice agent instrumentations

## [0.1.58] - 2025-11-28

- Added support for explicit filter params in usage utilities

## [0.1.57] - 2025-11-28

- Added support for trace list, and span list in usage tracking utility

## [0.1.56] - 2025-11-26

- Extended usage tracking utility to support cost tracking

## [0.1.56] - 2025-11-26

- Extended usage tracking utility to support cost tracking

## [0.1.55] - 2025-11-20

- Added utility to get session and tenant based usage
- Refactored litellm instrumentation
- Fixed bug in capturing ADK tool call args

## [0.1.54] - 2025-11-18

- Added support for agent type in spans

## [0.1.53] - 2025-11-17

- Added custom instrumentation for ADK framework
- Refactored DSPy instrumentation

## [0.1.52] - 2025-11-11

- Fixed attribute max length issue

## [0.1.51] - 2025-11-10

- Added custom instrumentation for Cerebras framework
- Fixed bug in traceloop instrumentation

## [0.1.50] - 2025-11-07

- Added custom dataset and entries

## [0.1.49] - 2025-11-06

- Fixed token count calculation for OpenAI response API

## [0.1.48] - 2025-11-05

- Added custom instrumentation for Groq framework

## [0.1.47] - 2025-10-21

- Added support for existing tracer provider usage

## [0.1.46] - 2025-10-17

- Fixed exception during add conversation
- Added support for observation type in spans

## [0.1.45] - 2025-09-29

- Added utility to locally block specific spans within a particular span scope.

## [0.1.44] - 2025-09-29

- Added utility to globally block specific spans from being exported to the tracing backend.

## [0.1.43] - 2025-09-17

- Fixed conversation content length issue
- Added utils module to handle common tasks

## [0.1.42] - 2025-09-09

- Refactored conversation attribute format to be more consistent with OpenTelemetry

## [0.1.41] - 2025-09-09

- Refactored codebase to remove duplicate code

## [0.1.40] - 2025-09-08

- Added span level conversation support

## [0.1.39] - 2025-09-02

- Refactored code to remove duplicate code

## [0.1.38] - 2025-09-02

- Fixed instrumentation name detection issue

## [0.1.37] - 2025-09-01

- Fixed context detachment issue in session manager

## [0.1.36] - 2025-09-01

- Added a trace level method set_prompt to set prompt on any active span

## [0.1.35] - 2025-09-01

- Patch fix for set_input and set_output methods to set attributes on root span if no span is provided
- Patch fix to create streaming aware decorators

## [0.1.34] - 2025-08-29

- Changed block spans from being exported to block root level spans from being exported

## [0.1.33] - 2025-08-29

- Added utility to block specific spans from being exported to the tracing backend.
- Fixed context detachment issue in span wrapper.

## [0.1.32] - 2025-08-28

- Added support for scrubbing sensitive data from spans.

## [0.1.31] - 2025-08-28

- Added custom instrumentation for LiteLLM framework

## [0.1.30] - 2025-08-27

- Added utility to set input and output data for any active span in a trace

[1.2.5]: https://github.com/KeyValueSoftwareSystems/netra-sdk-py/tree/main
