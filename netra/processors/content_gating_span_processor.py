"""Strip recorded content from spans when ``trace_content`` is off.

Turning ``trace_content`` off is a promise that prompts, completions, function
arguments and return values, HTTP bodies, SQL and URL query strings never leave the process. Each
instrumentor is expected to skip writing content itself, but that check has to
be remembered in every code path of every instrumentor. This processor is the
backstop: it removes content attributes from every span before export, whichever
code wrote them.

It is only installed when ``trace_content`` is off (see ``tracer.py``), and must
be registered before the exporting span processor, because every processor's
``on_end`` receives the same ``ReadableSpan`` and the exporter sees whatever is
left on it.

A span started while content capture was force-enabled for its context
(``override_enable_content_tracing``) is left untouched, matching how the
Traceloop instrumentors treat that override.
"""

import threading
from typing import Any, Callable, Dict, FrozenSet, Mapping, NamedTuple, Optional, Set, Tuple

from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import Event, ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.util import BoundedList

from netra.content_capture import is_content_override_active
from netra.netra_logger import get_logger
from netra.processors.utils import rebuild_attributes, replace_span_attributes

logger = get_logger(__name__)

# Attribute keys whose value is content. Covers the generic keys every Netra
# instrumentor and the decorators use, the OpenTelemetry GenAI semantic
# conventions, Traceloop's entity keys, and the instrumentor-specific keys that
# hold user or model text.
CONTENT_ATTRIBUTE_KEYS = frozenset(
    {
        # Netra generic (decorators, HTTP, most instrumentors)
        "input",
        "output",
        # Netra public APIs: Netra.set_input/set_output (normally promoted to
        # input/output by SpanIOProcessor, listed in case promotion is skipped),
        # Netra.add_conversation, and SpanWrapper.set_prompt/set_negative_prompt
        "netra.user.input",
        "netra.user.output",
        "conversation",
        "netra.prompt",
        "netra.negative_prompt",
        # Traceloop decorators
        "traceloop.entity.input",
        "traceloop.entity.output",
        # OpenTelemetry GenAI semantic conventions
        "gen_ai.prompt",
        "gen_ai.completion",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.retrieval.query.text",
        "gen_ai.retrieval.documents",
        "gen_ai.memory.query.text",
        "gen_ai.memory.records",
        "gen_ai.evaluation.explanation",
        "gen_ai.guardrail.input",
        "gen_ai.guardrail.output",
        # Instrumentor-specific
        "gen_ai.request.input",  # dspy
        "gen_ai.response.output",  # dspy
        "gen_ai.request.extra",  # deepgram, elevenlabs: free-form request data
        "gen_ai.request.previous_text",  # elevenlabs
        "gen_ai.request.next_text",  # elevenlabs
        "gen_ai.response.text",  # cartesia
        "gen_ai.response.summary.text",  # deepgram
        "gen_ai.response.summary.short",  # deepgram
        "gen_ai.response.summary.result",  # deepgram
        "gen_ai.response.topics",  # deepgram
        "gen_ai.response.intents",  # deepgram
        "deepgram.agent.history.content",
        "deepgram.agent.conversation.content",
        "deepgram.agent.thinking.content",
        "deepgram.agent.injection_refused.message",
        "gen_ai.agent.instructions",  # agno
        "gen_ai.agent.instruction",  # google_adk
        "gen_ai.actions.state_delta",  # google_adk session state, can hold replies
        "hermes.title",  # hermes_agent, generated from the conversation
        "gen_ai.hermes_agent.approval.description",  # hermes_agent, can quote the command
        "gen_ai.codex.command",  # codex
        "gen_ai.codex.file_changes",  # codex
        "gen_ai.agno.memory.input",  # agno
        "gen_ai.agno.agentos.context",  # agno
        "gen_ai.claude_code.structured_output",  # claude_agent_sdk
        "gen_ai.claude_code.permission_denials",  # claude_agent_sdk, holds tool inputs
        "gen_ai.task.input",  # langchain
        "gen_ai.task.output",  # langchain
        "gen_ai.bedrock.guardrail.input_filter",  # bedrock, the words that matched
        "gen_ai.bedrock.guardrail.output_filter",  # bedrock
        "mcp.response.value",  # mcp
        "process.command_args",  # click, asyncclick
        "llm.headers",  # dspy, free-form call arguments
        "gen_ai.headers",  # dspy
        "gen_ai.request.extra_body",  # langsmith's own OpenTelemetry export
        "gen_ai.request.extra_query",  # langsmith
        "langsmith.request.headers",
        "anthropic.tool_result.content",  # anthropic's own tracing, when content is opted in
        "pydantic_ai.user_prompt",
        "pydantic_ai.instructions",
        "pydantic_ai.final_output",
        "pydantic_ai.content",
        "pydantic_ai.message",
        "pydantic_ai.value",
        "pydantic_ai.result",
        "tool.arguments",  # llamaindex
        "tool.args",  # pydantic_ai
        "tool.kwargs",  # pydantic_ai
        "tool.result",  # pydantic_ai
        # SQL and its parameters
        "db.statement",
        "db.query.text",
        "db.statement.parameters",
        # URL query string (URLs that contain one are trimmed, see _URL_ATTRIBUTE_KEYS)
        "url.query",
        # Vector database queries (Chroma and Milvus filters are matched by suffix)
        "db.marqo.search.query",
        "pinecone.query.filter",
        "pinecone.query.queries",  # query vectors
        # LiveKit (written by livekit-agents itself; lk.pii.* is covered by prefix)
        "lk.chat_ctx",
        "lk.instructions",
        "lk.user_input",
        "lk.input_text",
        "lk.user_transcript",
        "lk.amd.transcript",
        "lk.response.text",
        "lk.response.function_calls",
        "lk.function_tool.arguments",
        "lk.function_tool.output",
    }
)

# Key prefixes whose attributes are content, except _METADATA_SUFFIXES and _METADATA_KEYS.
CONTENT_ATTRIBUTE_PREFIXES: Tuple[str, ...] = (
    "gen_ai.prompt.",
    "gen_ai.prompts.",
    "gen_ai.completion.",
    "gen_ai.completions.",
    "llm.prompts.",
    "llm.completions.",
    "retrieval.documents.",  # dspy retrieved passages
    "gen_ai.embeddings.",  # dspy embedded texts
    "pydantic_ai.system_prompts.",
    "pydantic_ai.tool_results.",
)

# Prefixes followed by a key the library's user chose, or that LiveKit marks as PII
# itself. No suffix is safe here: a customer's field may be called "role".
_FREE_FORM_PREFIXES: Tuple[str, ...] = (
    "lk.pii.",
    "gen_ai.prompt.variable.",  # livekit, values put into a prompt template
    "redis.search.",  # document fields, as redis.search.xdoc_<id>.<field>
)

# Metadata that shares a prefix with content.
_METADATA_KEYS = frozenset(
    {
        "gen_ai.prompt.name",
        "gen_ai.embeddings.dimension.count",
        "redis.search.index",
        "redis.search.total",
    }
)

# Namespaces of libraries that record their own objects or call arguments, some of them in
# OpenTelemetry code of the library itself, which never sees ``trace_content``. Any key is
# content unless its last part is listed, so a field added upstream is not exported.
_WEAVIATE_FIELDS = frozenset(
    {
        "additional_properties",
        "after",
        "class_name",
        "consistency_level",
        "id",
        "include_vector",
        "limit",
        "name",
        "node_name",
        "offset",
        "return_metadata",
        "return_properties",
        "return_references",
        "tenant",
        "uuid",
        "with_vector",
    }
)
_NAMESPACE_METADATA_FIELDS: Dict[str, FrozenSet[str]] = {
    "crewai.": frozenset(
        {
            "agent",
            "allow_delegation",
            "async_execution",
            "cache",
            "fingerprint",
            "human_input",
            "id",
            "max_execution_time",
            "max_iter",
            "max_rpm",
            "memory",
            "name",
            "planning",
            "process",
            "role",
            "share_crew",
            "token_usage",
            "tools",
            "usage_metrics",
            "verbose",
        }
    ),
    "weaviate.": _WEAVIATE_FIELDS,
    "db.weaviate.": _WEAVIATE_FIELDS,
    # Google ADK, written to the current span, which is Netra's own agent span
    "gcp.vertex.agent.": frozenset({"associated_event_ids", "event_id", "invocation_id", "session_id"}),
    "adk.experimental.": frozenset(
        {
            "chunk_count",
            "contents_count",
            "ended_with_error",
            "fingerprint",
            "hit",
            "invocations_used",
            "query_count",
            "source",  # which callback produced the response
        }
    ),
    # Google ADK's AutoTracingPlugin. An argument can have any name, so none is kept
    "adk.fn.arg.": frozenset(),
    "adk.fn.": frozenset({"exc_repr", "exc_type"}),
    "haystack.": frozenset(
        {
            "compacted",
            "description",  # of a tool
            "error",  # whether a tool failed
            "estimated_context_tokens",
            "execution_mode",
            "exit_conditions",
            "fully_qualified_type",
            "id",
            "input_spec",
            "input_types",
            "max_runs_per_component",
            "max_steps",
            "metadata",  # chosen by the application
            "name",
            "output_spec",
            "point",
            "rejected_count",
            "state_schema",
            "step",
            "steps_taken",
            "strategy",
            "target_tokens",
            "tools",
            "triggered",
            "type",
            "visits",
        }
    ),
    "mistral_ai.": frozenset(
        {"code", "doc_size_bytes", "id", "message", "name", "pages_processed", "total_tokens", "type"}  # error.message
    ),
}
_NAMESPACES: Tuple[str, ...] = tuple(_NAMESPACE_METADATA_FIELDS)


class _ScopeContent(NamedTuple):
    """Content that a library's own tracer writes under keys an application could also use."""

    keys: FrozenSet[str]
    # Any key under these is content unless its last part is in ``metadata_fields``.
    prefixes: Tuple[str, ...] = ()
    metadata_fields: FrozenSet[str] = frozenset()
    # When set, a span attribute without a dot in its key is content unless it is listed here.
    undotted_metadata_keys: Optional[FrozenSet[str]] = None


# Matched by instrumentation scope, so the same keys on an application's own spans are kept.
_SCOPE_CONTENT: Dict[str, _ScopeContent] = {
    # CrewAI's usage telemetry, which goes to the global tracer provider up to at least 1.15.10
    "crewai.telemetry": _ScopeContent(
        keys=frozenset(
            {
                "crew_agents",
                "crew_fingerprint_metadata",
                "crew_inputs",
                "crew_output",
                "crew_tasks",
                "crew_tasks_output",
                "formatted_description",
                "formatted_expected_output",
                "inputs",
                "task_fingerprint_metadata",
                "task_output",
            }
        )
    ),
    # Pydantic AI, when the application turns on its instrumentation. Each release adds plain keys
    # such as "prompt" and "transcript", so unknown plain keys are dropped
    "pydantic-ai": _ScopeContent(
        keys=frozenset(
            {
                "all_messages_events",
                "anthropic.input_transformations",
                "approval_reviewer.arguments",  # pydantic-ai-harness, arguments of the reviewed tool call
                "embeddings",
                "events",
                "file.path",
                "final_result",
                "inputs",
                "model_request_parameters",
                "model_settings",
                "openai.input_transformations",
                "process.command_line",
                "tool_arguments",
                "tool_call_judge.arguments",  # pydantic-ai-harness
                "tool_response",
            }
        ),
        prefixes=("pydantic_ai.",),
        metadata_fields=frozenset(
            {
                "answered_by",
                "approved",
                "attempt",
                "cause",
                "collapse_reason",
                "collapsed",
                "control_flow",
                "established_tokens",
                "failure_stage",
                "hit_ratio",
                "id",
                "input_tokens",
                "max_retries",
                "missed_tokens",
                "name",
                "namespace",
                "new_message_index",
                "not_enabled",
                "output_tokens",
                "provider",
                "realtime",
                "request_count",
                "request_id",
                "root_conversation_id",
                "status",
                "variable_instructions",
            }
        ),
        undotted_metadata_keys=frozenset(
            {
                "agent_name",
                "image_count",
                "input_image_count",
                "input_type",
                "inputs_count",
                "interrupted",
                "limiter_name",
                "max_queued",
                "max_running",
                "metadata",  # chosen by the application
                "model_name",
                "played_ms",
                "prompt_length",
                "source",  # which concurrency limit was reached
                "timestamp_count",
                "tool_call_ids",
                "tools",  # names
                "waiting_count",
            }
        ),
    ),
    # LiteLLM's "otel" callback, which copies the raw request and response to llm.<provider>.<field>
    "litellm": _ScopeContent(
        keys=frozenset(
            {
                "function_args",  # of database calls in LiteLLM's proxy
                "function_kwargs",
                "guardrail_response",
                "hidden_params",
                "input.value",
                "langfuse.observation.input",
                "langfuse.observation.output",
                "litellm.guardrail.response",
                # Other "metadata." keys hold identity, cost and the application's own values
                "metadata.mcp_tool_call_metadata",
                "metadata.prompt_management_metadata",
                "metadata.requester_custom_headers",
                "metadata.routing_decision",  # can quote words of the prompt
                "metadata.vector_store_request_metadata",
                "output.value",
            }
        ),
        prefixes=("llm.", "request.", "response."),
        metadata_fields=frozenset(
            {
                "created",
                "description",
                "finish_reason",
                "frequency_penalty",
                "id",
                "is_streaming",
                "json_schema",
                "max_completion_tokens",
                "max_tokens",
                "model",
                "model_name",
                "n",
                "name",
                "object",
                "parameters",
                "presence_penalty",
                "provider",
                "repetition_penalty",
                "role",
                "seed",
                "service_tier",
                "stop",
                "stop_reason",
                "stop_sequences",
                "stream",
                "system_fingerprint",
                "temperature",
                "token_type",
                "tool_choice",
                "tools",
                "top_k",
                "top_p",
                "total_tokens",
                "type",
                "usage",
                "user",
            }
        ),
    ),
    # Chroma, when its OpenTelemetry granularity setting is on
    "chromadb.telemetry.opentelemetry": _ScopeContent(keys=frozenset({"where", "where_document"})),
}

# Transformers traces its functions under one scope per module and records their arguments.
_TRANSFORMERS_SCOPE_PREFIX = "transformers."
_TRANSFORMERS_CONTENT = _ScopeContent(keys=frozenset(), prefixes=("args.", "kwargs."))

# LlamaIndex's OpenTelemetry package copies every field of its own events, prompts included.
_LLAMA_INDEX_SCOPE_NAME = "llamaindex.opentelemetry.tracer"
_LLAMA_INDEX_EVENT_SUFFIX = "Event"
_LLAMA_INDEX_EVENT_METADATA_KEYS = frozenset({"class_name", "id_", "span_id", "timestamp"})

# Under the indexed prefixes, these trailing fields describe a message without
# carrying its text, so they are kept.
_METADATA_SUFFIXES: Tuple[str, ...] = (".role", ".finish_reason")

# Keys that are content only when both the prefix and the suffix match; the same
# prefixes also carry counts, types and names.
_PARTIAL_CONTENT_PREFIXES: Tuple[str, ...] = (
    "pydantic_ai.request.parts.",
    "pydantic_ai.response.parts.",
    "db.chroma.",
    "db.milvus.",
    "gen_ai.agent.sub_agents.",  # google_adk
)
_PARTIAL_CONTENT_SUFFIXES: Tuple[str, ...] = (
    ".content",
    ".args",
    ".where",
    ".where_document",
    ".filter",
    ".instruction",
)

# Attributes holding a URL: the query string is content, the rest is kept.
_URL_ATTRIBUTE_KEYS = frozenset(
    {
        "http.url",
        "url.full",
        "http.target",
        "gen_ai.request.url",  # deepgram
        "gen_ai.request.callback",  # deepgram, elevenlabs
        "gen_ai.request.file_type",  # elevenlabs puts the cloud storage URL here
    }
)

# Conversation events and the generic keys that carry their text. The keys are content
# only on these events, so an application's own event may use them.
_MESSAGE_KEYS = frozenset({"content", "tool_calls"})
_EVENT_CONTENT_KEYS: Dict[str, FrozenSet[str]] = {
    # LiveKit
    "gen_ai.system.message": _MESSAGE_KEYS,
    "gen_ai.user.message": _MESSAGE_KEYS,
    "gen_ai.assistant.message": _MESSAGE_KEYS,
    "gen_ai.tool.message": _MESSAGE_KEYS,
    "gen_ai.choice": _MESSAGE_KEYS,
    # Codex
    "codex.steer": frozenset({"content"}),
    "codex.plan": frozenset({"text"}),
    "codex.reasoning": frozenset({"summary"}),
}

# Vector database events, and the only keys kept on them. Marqo and Milvus use the
# customer's own field names as keys, so the keys to remove can't be listed.
_VECTOR_EVENT_NAMES = frozenset({"db.query.result", "db.search.result", "db.query.embeddings"})
_VECTOR_EVENT_METADATA_KEYS = frozenset(
    {
        "db.query.result.id",
        "db.query.result.score",
        "db.query.result.distance",
        "db.search.query.id",
        "db.search.result.id",
        "db.search.result.score",
        "db.search.result.distance",
        "id",  # milvus query() returns the primary key under its field name, "id" by default
        "_id",  # marqo
        "_score",  # marqo
    }
)

# CrewAI names a task's span after the task description, which is prompt text.
_CREWAI_SCOPE_NAME = "opentelemetry.instrumentation.crewai.instrumentation"
_CREWAI_TASK_NAME_SUFFIX = ".task"
_CREWAI_TASK_SPAN_NAME = "crewai.task"

# Overrides are forgotten in ``on_end``; this bounds the ones of spans that never end.
_MAX_OVERRIDE_SPANS = 10_000


def is_content_attribute(key: str) -> bool:
    """Return True if the attribute *key* holds content that ``trace_content=False`` must not export."""
    if key in CONTENT_ATTRIBUTE_KEYS:
        return True
    if key.startswith(_FREE_FORM_PREFIXES):
        return key not in _METADATA_KEYS
    if key.startswith(CONTENT_ATTRIBUTE_PREFIXES):
        return key not in _METADATA_KEYS and not key.endswith(_METADATA_SUFFIXES)
    if key.startswith(_NAMESPACES):
        namespace = next(prefix for prefix in _NAMESPACES if key.startswith(prefix))
        return key.rsplit(".", 1)[-1] not in _NAMESPACE_METADATA_FIELDS[namespace]
    return key.startswith(_PARTIAL_CONTENT_PREFIXES) and key.endswith(_PARTIAL_CONTENT_SUFFIXES)


def _scope_content(scope_name: str) -> Optional[_ScopeContent]:
    """Return the extra content rule of a library's own tracer, or None for every other scope."""
    if scope_name.startswith(_TRANSFORMERS_SCOPE_PREFIX):
        return _TRANSFORMERS_CONTENT
    return _SCOPE_CONTENT.get(scope_name)


def _content_check(scope_name: str) -> Callable[[str], bool]:
    """Return the function that tells whether a key is content on spans of the scope *scope_name*."""
    rule = _scope_content(scope_name)
    if rule is None:
        return is_content_attribute

    def is_content(key: str) -> bool:
        if key in rule.keys or is_content_attribute(key):
            return True
        return key.startswith(rule.prefixes) and key.rsplit(".", 1)[-1] not in rule.metadata_fields

    return is_content


def _span_content_check(scope_name: str) -> Callable[[str], bool]:
    """Like ``_content_check``, for the attributes of a span rather than of its events."""
    is_content = _content_check(scope_name)
    rule = _scope_content(scope_name)
    if rule is None or rule.undotted_metadata_keys is None:
        return is_content
    metadata_keys = rule.undotted_metadata_keys
    return lambda key: is_content(key) or ("." not in key and key not in metadata_keys)


def _is_vector_event_content(key: str) -> bool:
    """Return True if *key* holds content on a vector database event."""
    return key not in _VECTOR_EVENT_METADATA_KEYS


def _without_content(attributes: Mapping[str, Any], is_content: Callable[[str], bool]) -> Mapping[str, Any]:
    """Return *attributes* without content keys and URL query strings.

    Returns:
        The same object when there is nothing to remove, so callers can skip the rewrite.
    """
    content_keys: Set[str] = set()
    trimmed_urls: Dict[str, str] = {}
    for key in attributes:
        if is_content(key):
            content_keys.add(key)
        elif key in _URL_ATTRIBUTE_KEYS:
            url = attributes[key]
            if isinstance(url, str) and "?" in url:
                trimmed_urls[key] = url.split("?", 1)[0]
    if not content_keys and not trimmed_urls:
        return attributes
    return {key: trimmed_urls.get(key, value) for key, value in attributes.items() if key not in content_keys}


def strip_event_attributes(name: str, attributes: Mapping[str, Any], scope_name: str = "") -> Mapping[str, Any]:
    """Return the attributes of the event *name* without content; the same object if it has none."""
    is_content = _content_check(scope_name)
    event_content_keys = _EVENT_CONTENT_KEYS.get(name)
    if event_content_keys is not None:
        return _without_content(attributes, lambda key: key in event_content_keys or is_content(key))
    if name in _VECTOR_EVENT_NAMES:
        return _without_content(attributes, _is_vector_event_content)
    if scope_name == _LLAMA_INDEX_SCOPE_NAME and name.endswith(_LLAMA_INDEX_EVENT_SUFFIX):
        return _without_content(attributes, lambda key: key not in _LLAMA_INDEX_EVENT_METADATA_KEYS)
    return _without_content(attributes, is_content)


def _scope_name(span: ReadableSpan) -> str:
    """Return the name of the instrumentation scope that created the span."""
    scope = span.instrumentation_scope
    return scope.name if scope else ""


def _strip_span_attributes(span: ReadableSpan) -> None:
    """Remove content from the span's attributes, keeping its limits and dropped count."""
    attributes = span.attributes
    if not attributes:
        return
    stripped = _without_content(attributes, _span_content_check(_scope_name(span)))
    if stripped is not attributes:
        replace_span_attributes(span, stripped)


def _strip_event(event: Event, scope_name: str) -> Event:
    """Return *event* without content, keeping its attribute limits and dropped count."""
    attributes = event.attributes
    if not attributes:
        return event
    stripped = strip_event_attributes(event.name, attributes, scope_name)
    if stripped is attributes:
        return event
    return Event(name=event.name, attributes=rebuild_attributes(attributes, stripped), timestamp=event.timestamp)


def _strip_span_events(span: ReadableSpan) -> None:
    """Replace the span's events with content-free copies, keeping its ``dropped_events`` count."""
    events = span._events
    if not events:
        return
    originals = tuple(events)
    scope_name = _scope_name(span)
    stripped = [_strip_event(event, scope_name) for event in originals]
    if all(new is old for new, old in zip(stripped, originals)):
        return
    if isinstance(events, BoundedList):
        bounded: Any = events  # its size limit is only on a private attribute, which the stubs leave out
        rebuilt = BoundedList.from_seq(bounded._dq.maxlen, stripped)
        rebuilt.dropped = events.dropped
        span._events = rebuilt
    else:
        span._events = tuple(stripped)


def _strip_span_name(span: ReadableSpan) -> None:
    """Replace the name of a CrewAI task span with a fixed one."""
    if _scope_name(span) == _CREWAI_SCOPE_NAME and span.name.endswith(_CREWAI_TASK_NAME_SUFFIX):
        span._name = _CREWAI_TASK_SPAN_NAME


class ContentGatingSpanProcessor(SpanProcessor):  # type: ignore[misc]
    """Remove content attributes from spans before export while ``trace_content`` is off."""

    def __init__(self) -> None:
        # Used as an ordered set, so the oldest entry can be dropped at the limit.
        self._override_span_ids: Dict[Tuple[int, int], None] = {}
        # Re-entrant, because garbage collection can end a span while the lock is held.
        self._lock = threading.RLock()

    def on_start(self, span: Span, parent_context: Optional[otel_context.Context] = None) -> None:
        """Remember spans started while content capture was force-enabled for their context.

        The override lives in the context, which is gone by ``on_end``, so it is
        captured here.
        """
        try:
            if is_content_override_active(parent_context) or is_content_override_active():
                span_context = span.get_span_context()
                with self._lock:
                    self._override_span_ids[(span_context.trace_id, span_context.span_id)] = None
                    if len(self._override_span_ids) > _MAX_OVERRIDE_SPANS:
                        self._override_span_ids.pop(next(iter(self._override_span_ids)), None)
        except Exception:
            logger.debug("ContentGatingSpanProcessor: failed to inspect content override", exc_info=True)

    def on_end(self, span: ReadableSpan) -> None:
        """Strip content from the span's name, attributes and events before the exporter sees it."""
        try:
            span_context = span.get_span_context()
            if span_context is not None:
                key = (span_context.trace_id, span_context.span_id)
                with self._lock:
                    is_overridden = key in self._override_span_ids
                    self._override_span_ids.pop(key, None)
                if is_overridden:
                    return

            _strip_span_name(span)
            _strip_span_attributes(span)
            _strip_span_events(span)
        except Exception:
            # Failing open would export the very content this processor exists to
            # withhold, so drop every attribute and event rather than
            # risk it. The span's status and message are kept, so an error stays visible.
            logger.exception("ContentGatingSpanProcessor: failed to strip content; dropping span attributes and events")
            try:
                span._attributes = {}
                span._events = ()
            except Exception:
                logger.debug("ContentGatingSpanProcessor: could not clear span attributes", exc_info=True)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """No-op; this processor holds no spans."""
        return True

    def shutdown(self) -> None:
        """No-op; this processor holds no resources."""
