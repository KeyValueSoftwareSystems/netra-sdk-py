import json
import re
import sys
import time
from collections.abc import Awaitable
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from opentelemetry import context as context_api
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import Span, SpanKind, Tracer, set_span_in_context
from opentelemetry.trace.status import Status, StatusCode

from netra.instrumentation.http.headers import sanitize_asgi_headers
from netra.instrumentation.libraries.agno.utils import (
    _ENTITY_SPAN_TYPE_MAP,
    ATTR_AGENT_CONVERSATION_ID,
    ATTR_AGENT_USER_ID,
    ATTR_AGENTOS_STREAM,
    ATTR_ENTITY,
    ATTR_HTTP_STATUS_CODE,
    LLM_SYSTEM_AGNO,
    NETRA_SPAN_TYPE,
    extract_agentos_attributes,
    extract_http_request_attributes,
    extract_knowledge_attributes,
    extract_memory_attributes,
    extract_vectordb_attributes,
    format_messages_as_input,
    format_response_as_output,
    get_tool_arguments,
    get_tool_name,
    is_assistant_response,
    is_run_content,
    serialize_value,
    set_agentos_request_input,
    set_agentos_response_output,
    set_request_attributes,
    set_response_attributes,
    should_suppress_instrumentation,
    update_active_span_with_system_prompt,
)
from netra.instrumentation.llm_common import (
    LLM_RESPONSE_DURATION,
    RELATIVE_TIME_TO_FIRST_TOKEN,
    TIME_TO_FIRST_TOKEN,
    AsyncLLMStream,
    BaseLLMStream,
    LLMStream,
    ProviderCancelled,
    ProviderError,
    atrace_call,
    record_failure,
    record_safely,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import (
    build_messages,
    merge_tool_call_deltas,
    model_as_dict,
    ordered_tool_calls,
    tool_call_entries,
)
from netra.instrumentation.span_utils import record_span_timing, should_send_prompts
from netra.netra_logger import get_logger
from netra.span_lifecycle import exception_message
from netra.span_wrapper import SpanType

logger = get_logger(__name__)

AGENT_RUN_SPAN = "agno.agent.run"
AGENT_CONTINUE_RUN_SPAN = "agno.agent.continue_run"
TEAM_RUN_SPAN = "agno.team.run"
WORKFLOW_RUN_SPAN = "agno.workflow.run"
TOOL_EXECUTE_SPAN = "agno.tool.execute"
VECTORDB_SEARCH_SPAN = "agno.vectordb.search"
VECTORDB_UPSERT_SPAN = "agno.vectordb.upsert"
MEMORY_ADD_SPAN = "agno.memory.add"
MEMORY_SEARCH_SPAN = "agno.memory.search"
KNOWLEDGE_SEARCH_SPAN = "agno.knowledge.search"
LLM_CALL_SPAN = "agno.llm.call"
AGENTOS_RUN_SPAN = "agno.agentos.run"

# What the names of the events about a run itself start with. A team's stream can also carry the
# events of its members' runs.
_RUN_EVENT_PREFIXES = {"agent": "Run", "team": "TeamRun", "workflow": "Workflow"}

# The context entry with a list, for the reasons of the current run's failure
_RUN_ERRORS_KEY = context_api.create_key("netra-agno-run-errors")

_AGENTOS_RUN_PATH_RE = re.compile(r"^/(agents|teams|workflows)/([^/]+)/runs$")
_AGENTOS_ENTITY_TYPE_MAP = {"agents": "agent", "teams": "team", "workflows": "workflow"}


def _start_span(
    tracer: Tracer,
    span_name: str,
    request_type: str,
) -> Tuple[Optional[Span], Any]:
    """Start a span and attach it to the current context.

    Args:
        tracer: OTel tracer instance.
        span_name: Name for the new span.
        request_type: Value written to ``llm.request.type`` on the span.

    Returns:
        ``(span, ctx_token)`` on success; ``(None, None)`` if span creation or
        context attachment fails.
    """
    try:
        span = tracer.start_span(span_name, kind=SpanKind.CLIENT, attributes={"llm.request.type": request_type})
    except Exception as e:
        logger.error("netra.instrumentation.libraries.agno: failed to start span for %s: %s", span_name, e)
        return None, None
    try:
        ctx_token = context_api.attach(set_span_in_context(span))
        return span, ctx_token
    except Exception as e:
        logger.error("netra.instrumentation.libraries.agno: failed to attach context for %s: %s", span_name, e)
        try:
            span.end()
        except Exception as e:
            logger.debug(
                "netra.instrumentation.libraries.agno: failed to end span during context attach cleanup: %s", e
            )
        return None, None


def _get_span_name(instance: Any, prefix: str, default: Optional[str] = None) -> str:
    """Build a dotted span name from the entity's ``name`` attribute.

    Args:
        instance: The Agno entity object.
        prefix: Span name prefix (e.g. ``"agno.agent.run"``).
        default: Fallback label when ``instance.name`` is absent.

    Returns:
        ``"{prefix}.{name}"`` if a name is available, otherwise ``prefix``.
    """
    name = getattr(instance, "name", None) or default or "unknown"
    return f"{prefix}.{name}" if name else prefix


def _set_common_span_attributes(span: Span, entity_type: str) -> None:
    """Set ``llm.system``, entity type, and span-type attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        entity_type: Entity type string (e.g. ``"agent"``, ``"tool"``, ``"llm"``).
    """
    span.set_attribute(SpanAttributes.LLM_SYSTEM, LLM_SYSTEM_AGNO)
    span.set_attribute(ATTR_ENTITY, entity_type)
    span.set_attribute(NETRA_SPAN_TYPE, _ENTITY_SPAN_TYPE_MAP.get(entity_type, SpanType.SPAN))


def _run_error(reason: Any) -> ProviderError:
    """Return the error for a failed run. ``reason`` may be a reply, so it is left out when content is off."""
    return ProviderError(str(reason if reason and should_send_prompts() else "The run failed"))


class _RunStream(BaseLLMStream):
    """Event handling for agent, team and workflow streams.

    Agno reports how a run ended in the last event of its stream.
    """

    _duration_attribute = None
    _chunk_event = None

    def __init__(self, span: Span, response: Any, entity_type: str = "agent") -> None:
        super().__init__(span, response)
        self._self_event_prefix = _RUN_EVENT_PREFIXES.get(entity_type, "Run")
        self._self_content_chunks: List[str] = []
        self._self_own_content_chunks: List[str] = []
        self._self_last_event: Any = None
        self._self_output_text = ""

    def _process_chunk(self, chunk: Any) -> None:
        self._self_last_event = chunk
        event_type = getattr(chunk, "event", None)
        prefix = self._self_event_prefix
        self._self_reply_complete = event_type in (f"{prefix}Completed", f"{prefix}Paused")
        content = getattr(chunk, "content", None)
        self._self_provider_error = None
        if event_type == f"{prefix}Error":
            self._self_provider_error = _run_error(content)
        elif event_type == f"{prefix}Cancelled":
            self._self_provider_error = ProviderCancelled("The run was cancelled")
        if not content:
            return
        if is_run_content(chunk):
            self._self_content_chunks.append(str(content))
        elif event_type == f"{prefix}Content":
            self._self_own_content_chunks.append(str(content))

    def _apply_response_attributes(self) -> None:
        """Write the run's content and token usage to the span."""
        if self._self_last_event is not None:
            self._self_output_text = set_response_attributes(self._self_span, self._self_last_event) or ""
        chunks = self._self_content_chunks
        if not chunks and not self._self_reply_complete:
            # The last event of a complete team run has all of its content.
            chunks = self._self_own_content_chunks
        if chunks:
            self._self_output_text = "".join(chunks)
            if should_send_prompts():
                self._self_span.set_attribute("output", self._self_output_text)

    def _output_text(self) -> str:
        return self._self_output_text


def _merge_streamed_tool_calls(tool_calls: List[Any]) -> List[Any]:
    """Join streamed OpenAI-style tool-call fragments, which carry an ``index``, into whole calls.

    Providers that stream whole calls carry no ``index``; their calls are returned as they are.
    """
    fragments = [model_as_dict(call) for call in tool_calls]
    if not all(fragment.get("index") is not None for fragment in fragments):
        return tool_calls
    message: Dict[str, Any] = {}
    merge_tool_call_deltas(message, fragments)
    return ordered_tool_calls(message["tool_calls"])


class _ModelStream(BaseLLMStream):
    """Chunk handling for the streams of Agno's models."""

    _chunk_event = None

    def __init__(self, span: Span, response: Any) -> None:
        super().__init__(span, response)
        self._self_content_chunks: List[str] = []
        self._self_tool_calls: List[Any] = []
        self._self_last_response: Any = None
        self._self_output_text = ""

    def _process_chunk(self, chunk: Any) -> None:
        self._self_last_response = chunk
        if not is_assistant_response(chunk):
            return
        content = getattr(chunk, "content", None)
        tool_calls = getattr(chunk, "tool_calls", None)
        if content or tool_calls:
            self._record_first_token()
        if content:
            self._self_content_chunks.append(str(content))
        if tool_calls:
            self._self_tool_calls.extend(tool_calls if isinstance(tool_calls, list) else [tool_calls])

    def _output_text(self) -> str:
        return self._self_output_text

    def _apply_response_attributes(self) -> None:
        """Write the collected reply to the span.

        Token usage is not written here: the underlying provider instrumentation
        reports it on its own child span, so setting it again double-counts.
        """
        output_str = None
        entries: List[Dict[str, Any]] = []
        if self._self_content_chunks:
            content = "".join(self._self_content_chunks)
            entries.append({"role": "assistant", "content": content})
            self._self_output_text = content
        # A reply can stream text and tool calls together, so the calls are recorded after the text.
        if self._self_tool_calls:
            try:
                tc_serialized = serialize_value(_merge_streamed_tool_calls(self._self_tool_calls), clean=True)
                if tc_serialized:
                    try:
                        entries.extend(tool_call_entries(json.loads(tc_serialized)))
                    except (json.JSONDecodeError, ValueError):
                        entries.append({"role": "assistant", "content": tc_serialized})
                    if not self._self_content_chunks:
                        self._self_output_text = tc_serialized
            except Exception as e:
                logger.debug(
                    "netra.instrumentation.libraries.agno: failed to serialize tool_calls for LLM output: %s", e
                )
        if entries:
            output_str = build_messages(entries)
        elif self._self_last_response is not None:
            output_str = format_response_as_output(self._self_last_response)
            self._self_output_text = output_str if output_str else ""
        if output_str and should_send_prompts():
            self._self_span.set_attribute("output", output_str)


class SpanStreamingWrapper(_RunStream, LLMStream):
    """Sync streaming wrapper for agent/team/workflow spans."""


class AsyncSpanStreamingWrapper(_RunStream, AsyncLLMStream):
    """Async streaming wrapper for agent/team/workflow spans."""


class LlmSpanStreamingWrapper(_ModelStream, LLMStream):
    """Sync streaming wrapper for LLM model spans."""


class AsyncLlmSpanStreamingWrapper(_ModelStream, AsyncLLMStream):
    """Async streaming wrapper for LLM model spans."""


def run_failure_wrapper(
    wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Any:
    """Wrap the function that Agno calls while it handles the exception that ended a run.

    Agno returns the failed run without that exception, and only has its text in ``content`` if
    the model had not replied yet.
    """
    errors: Any = context_api.get_value(_RUN_ERRORS_KEY)
    error = sys.exc_info()[1]
    if errors is not None and error is not None:
        errors.append(exception_message(error))
    return wrapped(*args, **kwargs)


def _record_run_response(errors: List[str], span: Span, response: Any) -> None:
    """Record what a run returned.

    Args:
        errors: Why the run failed, as far as Agno has shown it.
        span: The span of the run.
        response: What the run returned.

    Raises:
        ProviderError: When the run failed or was cancelled. Agno returns that instead of raising it.
    """
    record_safely(set_response_attributes, span, response)
    status = getattr(response, "status", None)
    status = getattr(status, "value", status)
    if status == "ERROR":
        # Older releases don't show the reason: their ``content`` has it, or the reply if there was one.
        raise _run_error(errors[-1] if errors else getattr(response, "content", None))
    if status == "CANCELLED":
        raise ProviderCancelled("The run was cancelled")


def _make_run_wrapper(span_prefix: str, entity_type: str, is_async: bool = False) -> Callable[..., Any]:
    """Factory producing run/arun wrappers for agent, team, and workflow.

    Args:
        span_prefix: Span name prefix (e.g. ``"agno.agent.run"``).
        entity_type: Entity type string written to the span (e.g. ``"agent"``).
        is_async: If ``True``, returns an async-capable wrapper.

    Returns:
        A callable that accepts a ``Tracer`` and returns a ``wrapt``-compatible wrapper.
    """

    stream_class = AsyncSpanStreamingWrapper if is_async else SpanStreamingWrapper

    def outer(tracer: Tracer) -> Callable[..., Any]:
        def wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
        ) -> Any:
            if should_suppress_instrumentation():
                return wrapped(*args, **kwargs)
            span_name = _get_span_name(instance, span_prefix)
            attributes = {"llm.request.type": entity_type}
            errors: List[str] = []
            record_response = partial(_record_run_response, errors)

            def call() -> Any:
                token = context_api.attach(context_api.set_value(_RUN_ERRORS_KEY, errors))
                try:
                    return wrapped(*args, **kwargs)
                finally:
                    context_api.detach(token)

            async def acall() -> Any:
                token = context_api.attach(context_api.set_value(_RUN_ERRORS_KEY, errors))
                try:
                    return await wrapped(*args, **kwargs)
                finally:
                    context_api.detach(token)

            def record_request(span: Span) -> None:
                set_request_attributes(span, instance, args, kwargs, entity_type)

            # ``stream`` can also be set on the agent. An async run without it returns a coroutine.
            is_streaming = kwargs.get("stream")
            if is_streaming is None:
                is_streaming = getattr(instance, "stream", None)
            if is_async and not is_streaming:
                return atrace_call(tracer, span_name, attributes, acall, record_request, record_response)
            return trace_stream(
                tracer,
                span_name,
                attributes,
                call,
                record_request,
                record_response,
                partial(stream_class, entity_type=entity_type),
            )

        return wrapper

    return outer


agent_run_wrapper = _make_run_wrapper(AGENT_RUN_SPAN, "agent")
agent_arun_wrapper = _make_run_wrapper(AGENT_RUN_SPAN, "agent", is_async=True)
team_run_wrapper = _make_run_wrapper(TEAM_RUN_SPAN, "team")
team_arun_wrapper = _make_run_wrapper(TEAM_RUN_SPAN, "team", is_async=True)
workflow_run_wrapper = _make_run_wrapper(WORKFLOW_RUN_SPAN, "workflow")
workflow_arun_wrapper = _make_run_wrapper(WORKFLOW_RUN_SPAN, "workflow", is_async=True)


# continue_run streams exactly like run (stream=True returns an iterator of events), so it is wrapped the
# same way; wrapping it as non-streaming broke `async for` over a traced acontinue_run(stream=True).
agent_continue_run_wrapper = _make_run_wrapper(AGENT_CONTINUE_RUN_SPAN, "agent")
agent_acontinue_run_wrapper = _make_run_wrapper(AGENT_CONTINUE_RUN_SPAN, "agent", is_async=True)


def _set_tool_span_attrs(
    span: Span,
    instance: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    tool_name: str,
) -> None:
    """Set request attributes and tool call arguments on a tool span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno FunctionCall object.
        args: Positional arguments from the wrapped call.
        kwargs: Keyword arguments from the wrapped call.
        tool_name: Tool name used in warning log messages.
    """
    try:
        set_request_attributes(span, instance, args, kwargs, "tool")
    except Exception as e:
        logger.warning(
            "netra.instrumentation.libraries.agno: failed to set request attributes for %s: %s", tool_name, e
        )
    if not should_send_prompts():
        return
    try:
        arguments = get_tool_arguments(instance, kwargs)
        if arguments:
            span.set_attribute("input", arguments)
    except Exception as e:
        logger.warning("netra.instrumentation.libraries.agno: failed to set tool arguments for %s: %s", tool_name, e)


def _record_tool_response(span: Span, response: Any) -> None:
    if response is not None and should_send_prompts():
        span.set_attribute("output", serialize_value(response, clean=True))


def tool_execute_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Return a sync wrapper for ``FunctionCall.execute``.

    Args:
        tracer: OTel tracer instance.

    Returns:
        A ``wrapt``-compatible wrapper function that creates a tool span per invocation.
    """

    def wrapper(
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        tool_name = get_tool_name(instance)
        return trace_call(
            tracer,
            tool_name,
            {"llm.request.type": "tool"},
            partial(wrapped, *args, **kwargs),
            lambda span: _set_tool_span_attrs(span, instance, args, kwargs, tool_name),
            _record_tool_response,
        )

    return wrapper


def tool_aexecute_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Return an async wrapper for ``FunctionCall.aexecute``.

    Args:
        tracer: OTel tracer instance.

    Returns:
        A ``wrapt``-compatible async wrapper function that creates a tool span per invocation.
    """

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        tool_name = get_tool_name(instance)
        return await atrace_call(
            tracer,
            tool_name,
            {"llm.request.type": "tool"},
            partial(wrapped, *args, **kwargs),
            lambda span: _set_tool_span_attrs(span, instance, args, kwargs, tool_name),
            _record_tool_response,
        )

    return wrapper


def _make_simple_sync_wrapper(
    get_span_name_fn: Callable[[Any], str],
    request_type: str,
    set_attrs_fn: Callable[[Span, Any, Tuple[Any, ...], Dict[str, Any]], None],
) -> Callable[..., Any]:
    """Factory for non-streaming synchronous span wrappers with custom attribute setup.

    Args:
        get_span_name_fn: Callable that derives the span name from the entity instance.
        request_type: Entity type string written to the span (e.g. ``"vectordb"``).
        set_attrs_fn: Callable ``(span, instance, args, kwargs)`` that sets entity-specific attributes.

    Returns:
        A callable that accepts a ``Tracer`` and returns a ``wrapt``-compatible wrapper.
    """

    def outer(tracer: Tracer) -> Callable[..., Any]:
        def wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
        ) -> Any:
            if should_suppress_instrumentation():
                return wrapped(*args, **kwargs)

            return trace_call(
                tracer,
                get_span_name_fn(instance),
                {"llm.request.type": request_type},
                partial(wrapped, *args, **kwargs),
                lambda span: set_attrs_fn(span, instance, args, kwargs),
                lambda span, response: None,
            )

        return wrapper

    return outer


def _vectordb_search_attrs(span: Span, instance: Any, args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
    """Set common and VectorDB search attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno VectorDb object.
        args: Positional arguments; ``args[0]`` is the search query.
        _kwargs: Keyword arguments (unused).
    """
    _set_common_span_attributes(span, "vectordb")
    span.set_attributes(extract_vectordb_attributes(instance, "search"))
    if args and should_send_prompts():
        span.set_attribute("input", str(args[0]))


def _vectordb_upsert_attrs(span: Span, instance: Any, _args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
    """Set common and VectorDB upsert attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno VectorDb object.
        _args: Positional arguments (unused).
        _kwargs: Keyword arguments (unused).
    """
    _set_common_span_attributes(span, "vectordb")
    span.set_attributes(extract_vectordb_attributes(instance, "upsert"))


def _memory_add_attrs(span: Span, instance: Any, args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
    """Set common and memory add attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno Memory or MemoryManager object.
        args: Positional arguments passed to ``add_user_memory``.
        _kwargs: Keyword arguments (unused).
    """
    _set_common_span_attributes(span, "memory")
    span.set_attributes(extract_memory_attributes(instance, args, "add_user_memory"))


def _memory_search_attrs(span: Span, instance: Any, args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
    """Set common and memory search attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno Memory or MemoryManager object.
        args: Positional arguments passed to ``search_user_memories``.
        _kwargs: Keyword arguments (unused).
    """
    _set_common_span_attributes(span, "memory")
    span.set_attributes(extract_memory_attributes(instance, args, "search_user_memories"))


def _knowledge_search_attrs(span: Span, instance: Any, args: Tuple[Any, ...], _kwargs: Dict[str, Any]) -> None:
    """Set common and knowledge search attributes on a span.

    Args:
        span: The active OpenTelemetry span.
        instance: The Agno Knowledge or AgentKnowledge object.
        args: Positional arguments; ``args[0]`` is the search query.
        _kwargs: Keyword arguments (unused).
    """
    _set_common_span_attributes(span, "knowledge")
    span.set_attributes(extract_knowledge_attributes(instance))
    if args and should_send_prompts():
        span.set_attribute("input", str(args[0]))


vectordb_search_wrapper = _make_simple_sync_wrapper(
    get_span_name_fn=lambda inst: _get_span_name(inst, VECTORDB_SEARCH_SPAN, type(inst).__name__),
    request_type="vectordb",
    set_attrs_fn=_vectordb_search_attrs,
)

vectordb_upsert_wrapper = _make_simple_sync_wrapper(
    get_span_name_fn=lambda inst: _get_span_name(inst, VECTORDB_UPSERT_SPAN, type(inst).__name__),
    request_type="vectordb",
    set_attrs_fn=_vectordb_upsert_attrs,
)

memory_add_wrapper = _make_simple_sync_wrapper(
    get_span_name_fn=lambda _: MEMORY_ADD_SPAN,
    request_type="memory",
    set_attrs_fn=_memory_add_attrs,
)

memory_search_wrapper = _make_simple_sync_wrapper(
    get_span_name_fn=lambda _: MEMORY_SEARCH_SPAN,
    request_type="memory",
    set_attrs_fn=_memory_search_attrs,
)

knowledge_search_wrapper = _make_simple_sync_wrapper(
    get_span_name_fn=lambda _: KNOWLEDGE_SEARCH_SPAN,
    request_type="knowledge",
    set_attrs_fn=_knowledge_search_attrs,
)


def _model_name(instance: Any) -> str:
    """Return the name of a model's span, which is also recorded as the requested model."""
    return getattr(instance, "id", None) or getattr(instance, "name", None) or type(instance).__name__


def _record_model_request(span: Span, instance: Any, messages: Any) -> None:
    """Record a model call's attributes and its messages."""
    span.set_attribute(SpanAttributes.LLM_SYSTEM, LLM_SYSTEM_AGNO)
    span.set_attribute(ATTR_ENTITY, "llm")
    span.set_attribute(NETRA_SPAN_TYPE, _ENTITY_SPAN_TYPE_MAP.get("llm", SpanType.SPAN))
    span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, _model_name(instance))
    if messages and should_send_prompts():
        input_str = format_messages_as_input(messages)
        if input_str:
            span.set_attribute("input", input_str)


def _record_model_response(span: Span, response: Any, assistant_message: Any) -> None:
    """Record the reply to a model call that doesn't stream."""
    end_time = time.time()
    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
    if not should_send_prompts():
        return
    output_str = format_response_as_output(assistant_message)
    if not output_str and response is not None:
        output_str = format_response_as_output(response)
    if output_str:
        span.set_attribute("output", output_str)


def _make_model_wrapper(trace: Callable[..., Any]) -> Callable[[Tracer], Callable[..., Any]]:
    """Factory for the wrappers of ``Model._process_model_response`` and its async version.

    Args:
        trace: ``trace_call`` or ``atrace_call``.
    """

    def outer(tracer: Tracer) -> Callable[..., Any]:
        def wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
        ) -> Any:
            messages = args[0] if args else kwargs.get("messages")
            assistant_message = args[1] if len(args) > 1 else kwargs.get("assistant_message")
            if messages:
                record_safely(update_active_span_with_system_prompt, messages)
            return trace(
                tracer,
                _model_name(instance),
                {"llm.request.type": "llm"},
                partial(wrapped, *args, **kwargs),
                lambda span: _record_model_request(span, instance, messages),
                lambda span, response: _record_model_response(span, response, assistant_message),
            )

        return wrapper

    return outer


def _make_model_stream_wrapper(stream_class: Callable[[Span, Any], Any]) -> Callable[[Tracer], Callable[..., Any]]:
    """Factory for the wrappers of ``Model.process_response_stream`` and its async version."""

    def outer(tracer: Tracer) -> Callable[..., Any]:
        def wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
        ) -> Any:
            messages = args[0] if args else kwargs.get("messages")
            if messages:
                record_safely(update_active_span_with_system_prompt, messages)
            return trace_stream(
                tracer,
                _model_name(instance),
                {"llm.request.type": "llm"},
                partial(wrapped, *args, **kwargs),
                lambda span: _record_model_request(span, instance, messages),
                lambda span, response: None,
                stream_class,
            )

        return wrapper

    return outer


model_response_capture_wrapper = _make_model_wrapper(trace_call)
model_aresponse_capture_wrapper = _make_model_wrapper(atrace_call)
model_response_stream_capture_wrapper = _make_model_stream_wrapper(LlmSpanStreamingWrapper)
model_aresponse_stream_capture_wrapper = _make_model_stream_wrapper(AsyncLlmSpanStreamingWrapper)


class AgentOSTracingMiddleware:
    """ASGI middleware that creates a root span for each AgentOS run request.

    Only intercepts POST ``/agents/{id}/runs``, ``/teams/{id}/runs``, and
    ``/workflows/{id}/runs`` endpoints. All other paths pass through unchanged.
    """

    def __init__(self, app: Any, agent_os: Any, tracer: Tracer) -> None:
        self._app = app
        self._agent_os = agent_os
        self._tracer = tracer

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        method: str = scope.get("method", "")

        if method != "POST":
            await self._app(scope, receive, send)
            return

        match = _AGENTOS_RUN_PATH_RE.match(path)
        if not match:
            await self._app(scope, receive, send)
            return

        entity_type = _AGENTOS_ENTITY_TYPE_MAP.get(match.group(1), match.group(1))
        entity_id = match.group(2)
        span_name = f"{AGENTOS_RUN_SPAN}.{entity_type}"

        span, ctx_token = _start_span(self._tracer, span_name, "agentos")
        if span is None:
            await self._app(scope, receive, send)
            return

        try:
            _set_common_span_attributes(span, "agentos")
            attrs = extract_agentos_attributes(self._agent_os, entity_type, entity_id)
            span.set_attributes(attrs)
        except Exception as e:
            logger.warning("netra.instrumentation.libraries.agno: failed to set AgentOS span attributes: %s", e)

        try:
            http_attrs = extract_http_request_attributes(scope)
            if http_attrs:
                span.set_attributes(http_attrs)
        except Exception as e:
            logger.warning("netra.instrumentation.libraries.agno: failed to set HTTP request attributes: %s", e)

        # Buffer the request body to extract run attributes, then replay it for the inner app
        body_parts: List[bytes] = []
        try:
            while True:
                message = await receive()
                if message.get("type") == "http.request":
                    chunk = message.get("body", b"")
                    if chunk:
                        body_parts.append(chunk)
                    if not message.get("more_body", False):
                        break
                elif message.get("type") == "http.disconnect":
                    break
        except Exception as e:
            logger.debug("netra.instrumentation.libraries.agno: failed to buffer request body: %s", e)

        body = b"".join(body_parts)
        is_streaming = False
        capture_content = should_send_prompts()
        try:
            if capture_content:
                set_agentos_request_input(span, scope, body)
        except Exception as e:
            logger.warning("netra.instrumentation.libraries.agno: failed to set AgentOS request input: %s", e)
        payload: Optional[Dict[str, Any]] = None
        if body:
            try:
                payload = json.loads(body)
            except (json.JSONDecodeError, ValueError) as e:
                logger.debug(
                    "netra.instrumentation.libraries.agno: request body is not valid JSON, skipping payload extraction: %s",
                    e,
                )
        if payload:
            try:
                if session_id := payload.get("session_id"):
                    span.set_attribute(ATTR_AGENT_CONVERSATION_ID, str(session_id))
                if user_id := payload.get("user_id"):
                    span.set_attribute(ATTR_AGENT_USER_ID, str(user_id))
                if (stream := payload.get("stream")) is not None:
                    is_streaming = bool(stream)
                    span.set_attribute(ATTR_AGENTOS_STREAM, is_streaming)
                if (context := payload.get("context")) and capture_content:
                    span.set_attribute(
                        "gen_ai.agno.agentos.context",
                        json.dumps(context) if not isinstance(context, str) else context,
                    )
            except Exception as e:
                logger.debug(
                    "netra.instrumentation.libraries.agno: failed to extract AgentOS request attributes: %s", e
                )

        response_status: List[int] = []
        response_headers: List[List[Any]] = [[]]
        response_body_parts: List[bytes] = []

        async def _capturing_send(message: Dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                response_status.append(message.get("status", 0))
                response_headers[0] = list(message.get("headers", []))
            elif message.get("type") == "http.response.body":
                chunk = message.get("body", b"")
                if chunk and capture_content and not is_streaming:
                    response_body_parts.append(chunk)
            await send(message)

        body_consumed = False

        async def _buffered_receive() -> Dict[str, Any]:
            nonlocal body_consumed
            if not body_consumed:
                body_consumed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return cast(Dict[str, Any], await receive())

        error: Optional[BaseException] = None
        try:
            await self._app(scope, _buffered_receive, _capturing_send)
        except BaseException as e:
            error = e
            raise
        finally:
            try:
                if response_status:
                    status_code = response_status[0]
                    span.set_attribute(ATTR_HTTP_STATUS_CODE, status_code)
                    if capture_content and not is_streaming:
                        set_agentos_response_output(
                            span, status_code, response_headers[0], b"".join(response_body_parts)
                        )
                    elif capture_content:
                        span.set_attribute(
                            "output",
                            json.dumps(
                                {
                                    "status_code": status_code,
                                    "headers": sanitize_asgi_headers(response_headers[0]),
                                    "body": "<streaming>",
                                }
                            ),
                        )
            except Exception as e:
                logger.warning("netra.instrumentation.libraries.agno: failed to set AgentOS response attributes: %s", e)
            try:
                if error is not None:
                    record_failure(span, error)
                else:
                    span.set_status(Status(StatusCode.OK))
            except Exception as e:
                logger.error("netra.instrumentation.libraries.agno: failed to finalise AgentOS span: %s", e)
            try:
                if ctx_token is not None:
                    context_api.detach(ctx_token)
            except Exception as e:
                logger.debug("netra.instrumentation.libraries.agno: failed to detach AgentOS span context: %s", e)
            try:
                span.end()
            except Exception as e:
                logger.error("netra.instrumentation.libraries.agno: failed to end AgentOS span: %s", e)


def agentos_get_app_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrap ``AgentOS.get_app()`` to inject the AgentOS tracing middleware.

    Guards against double-injection when ``get_app()`` is called multiple times
    on the same ``AgentOS`` instance.

    Also ensures FastAPI instrumentation is applied to the AgentOS app even when
    ``agno.os.app`` was imported before ``FastAPIInstrumentor._instrument()`` ran
    (i.e. before ``fastapi.FastAPI`` was replaced with ``_InstrumentedFastAPI``).
    In that case ``_make_app()`` uses the original class and the app is plain, so
    we call ``FastAPIInstrumentor.instrument_app`` here explicitly.
    """

    def wrapper(
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        app = wrapped(*args, **kwargs)
        if app is None:
            return app

        if getattr(instance, "_netra_agentos_middleware_injected", False):
            return app

        # Apply FastAPI (OTel HTTP) instrumentation if it hasn't been applied yet.
        # This handles the case where agno.os.app was imported before netra.init()
        # so AgentOS._make_app() created a plain fastapi.FastAPI instance instead
        # of the patched _InstrumentedFastAPI subclass.
        if not getattr(app, "_is_instrumented_by_opentelemetry", False):
            try:
                from netra.instrumentation.libraries.fastapi import FastAPIInstrumentor

                FastAPIInstrumentor.instrument_app(app)
            except Exception as e:
                logger.debug(
                    "netra.instrumentation.libraries.agno: could not apply FastAPI instrumentation to AgentOS app: %s",
                    e,
                )

        try:
            app.add_middleware(AgentOSTracingMiddleware, agent_os=instance, tracer=tracer)
            try:
                instance._netra_agentos_middleware_injected = True
            except Exception as e:
                logger.debug("netra.instrumentation.libraries.agno: failed to set middleware injected flag: %s", e)
        except Exception as e:
            logger.warning("netra.instrumentation.libraries.agno: failed to inject AgentOS tracing middleware: %s", e)

        return app

    return wrapper
