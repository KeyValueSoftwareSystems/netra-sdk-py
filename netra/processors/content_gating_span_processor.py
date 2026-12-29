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
from typing import Any, Callable, Dict, Mapping, Optional, Set, Tuple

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
        # Instrumentor-specific
        "gen_ai.request.input",  # dspy
        "gen_ai.response.output",  # dspy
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
        "gen_ai.codex.command",  # codex
        "gen_ai.codex.file_changes",  # codex
        "gen_ai.memory.query.text",  # agno
        "gen_ai.agno.memory.input",  # agno
        "gen_ai.agno.agentos.context",  # agno
        "gen_ai.retrieval.query.text",  # agno
        "gen_ai.claude_code.structured_output",  # claude_agent_sdk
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
        "lk.response.text",
        "lk.function_tool.arguments",
        "lk.function_tool.output",
    }
)

# Key prefixes whose every attribute is content (indexed prompt/completion keys,
# and LiveKit's attributes it marks as PII itself).
CONTENT_ATTRIBUTE_PREFIXES: Tuple[str, ...] = (
    "gen_ai.prompt.",
    "gen_ai.prompts.",
    "gen_ai.completion.",
    "gen_ai.completions.",
    "llm.prompts.",
    "llm.completions.",
    "lk.pii.",
    "retrieval.documents.",  # dspy retrieved passages
    "gen_ai.embeddings.",  # dspy embedded texts
    "pydantic_ai.system_prompts.",
    "pydantic_ai.tool_results.",
)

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
)
_PARTIAL_CONTENT_SUFFIXES: Tuple[str, ...] = (".content", ".args", ".where", ".where_document", ".filter")

# Attributes holding a URL: the query string is content, the rest is kept.
_URL_ATTRIBUTE_KEYS = frozenset(
    {
        "http.url",
        "url.full",
        "http.target",
        "gen_ai.request.url",  # deepgram
        "gen_ai.request.file_type",  # elevenlabs puts the cloud storage URL here
    }
)

# Conversation events (LiveKit) and the generic keys that carry their text. The keys
# are content only on these events, so an application's own event may use them.
_MESSAGE_EVENT_NAMES = frozenset(
    {
        "gen_ai.system.message",
        "gen_ai.user.message",
        "gen_ai.assistant.message",
        "gen_ai.tool.message",
        "gen_ai.choice",
    }
)
_MESSAGE_EVENT_CONTENT_KEYS = frozenset({"content", "tool_calls"})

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
        "_id",  # marqo
        "_score",  # marqo
    }
)


def is_content_attribute(key: str) -> bool:
    """Return True if the attribute *key* holds content that ``trace_content=False`` must not export."""
    if key in CONTENT_ATTRIBUTE_KEYS:
        return True
    if key.startswith(CONTENT_ATTRIBUTE_PREFIXES):
        return key.startswith("lk.pii.") or not key.endswith(_METADATA_SUFFIXES)
    return key.startswith(_PARTIAL_CONTENT_PREFIXES) and key.endswith(_PARTIAL_CONTENT_SUFFIXES)


def _is_message_event_content(key: str) -> bool:
    """Return True if *key* holds content on a conversation event."""
    return key in _MESSAGE_EVENT_CONTENT_KEYS or is_content_attribute(key)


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


def strip_event_attributes(name: str, attributes: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the attributes of the event *name* without content; the same object if it has none."""
    if name in _MESSAGE_EVENT_NAMES:
        return _without_content(attributes, _is_message_event_content)
    if name in _VECTOR_EVENT_NAMES:
        return _without_content(attributes, _is_vector_event_content)
    return _without_content(attributes, is_content_attribute)


def _strip_span_attributes(span: ReadableSpan) -> None:
    """Remove content from the span's attributes, keeping its limits and dropped count."""
    attributes = span.attributes
    if not attributes:
        return
    stripped = _without_content(attributes, is_content_attribute)
    if stripped is not attributes:
        replace_span_attributes(span, stripped)


def _strip_event(event: Event) -> Event:
    """Return *event* without content, keeping its attribute limits and dropped count."""
    attributes = event.attributes
    if not attributes:
        return event
    stripped = strip_event_attributes(event.name, attributes)
    if stripped is attributes:
        return event
    return Event(name=event.name, attributes=rebuild_attributes(attributes, stripped), timestamp=event.timestamp)


def _strip_span_events(span: ReadableSpan) -> None:
    """Replace the span's events with content-free copies, keeping its ``dropped_events`` count."""
    events = span._events
    if not events:
        return
    originals = tuple(events)
    stripped = [_strip_event(event) for event in originals]
    if all(new is old for new, old in zip(stripped, originals)):
        return
    if isinstance(events, BoundedList):
        rebuilt = BoundedList.from_seq(events._dq.maxlen, stripped)
        rebuilt.dropped = events.dropped
        span._events = rebuilt
    else:
        span._events = tuple(stripped)


class ContentGatingSpanProcessor(SpanProcessor):  # type: ignore[misc]
    """Remove content attributes from spans before export while ``trace_content`` is off."""

    def __init__(self) -> None:
        self._override_span_ids: Set[Tuple[int, int]] = set()
        self._lock = threading.Lock()

    def on_start(self, span: Span, parent_context: Optional[otel_context.Context] = None) -> None:
        """Remember spans started while content capture was force-enabled for their context.

        The override lives in the context, which is gone by ``on_end``, so it is
        captured here.
        """
        try:
            if is_content_override_active(parent_context) or is_content_override_active():
                span_context = span.get_span_context()
                with self._lock:
                    self._override_span_ids.add((span_context.trace_id, span_context.span_id))
        except Exception:
            logger.debug("ContentGatingSpanProcessor: failed to inspect content override", exc_info=True)

    def on_end(self, span: ReadableSpan) -> None:
        """Strip content attributes from the span and its events before the exporter sees it."""
        try:
            span_context = span.get_span_context()
            key = (span_context.trace_id, span_context.span_id)
            with self._lock:
                if key in self._override_span_ids:
                    self._override_span_ids.discard(key)
                    return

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
