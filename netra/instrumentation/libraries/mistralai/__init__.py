"""OpenTelemetry Mistral AI instrumentation"""

from functools import partial
from importlib import import_module
from types import SimpleNamespace
from typing import Any, Callable, Collection, Dict, Optional, Tuple

from opentelemetry import context as context_api
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import (
    _SUPPRESS_INSTRUMENTATION_KEY,
    unwrap,
)
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_RESPONSE_ID
from opentelemetry.semconv_ai import (
    SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY,
    LLMRequestTypeValues,
    SpanAttributes,
)
from opentelemetry.trace import Span, get_tracer
from wrapt import wrap_function_wrapper

from netra.content_capture import is_content_capture_enabled
from netra.instrumentation.libraries.mistralai.config import Config
from netra.instrumentation.libraries.mistralai.utils import dont_throw
from netra.instrumentation.libraries.mistralai.version import __version__
from netra.instrumentation.llm_common import (
    AsyncLLMStream,
    BaseLLMStream,
    LLMStream,
    atrace_call,
    atrace_stream,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import (
    build_messages,
    content_text,
    merge_tool_call_deltas,
    model_as_dict,
    ordered_tool_calls,
    set_finish_reason,
    tool_call_entries,
)
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_instruments = ("mistralai >= 1.0.0",)

# ``module`` is relative to the package that holds the client (see ``_client_package``).
WRAPPED_METHODS = [
    {
        "module": "chat",
        "object": "Chat",
        "method": "complete",
        "span_name": "mistralai.chat.complete",
        "streaming": False,
        "is_async": False,
    },
    {
        "module": "chat",
        "object": "Chat",
        "method": "complete_async",
        "span_name": "mistralai.chat.complete_async",
        "streaming": False,
        "is_async": True,
    },
    {
        "module": "chat",
        "object": "Chat",
        "method": "stream",
        "span_name": "mistralai.chat.stream",
        "streaming": True,
        "is_async": False,
    },
    {
        "module": "chat",
        "object": "Chat",
        "method": "stream_async",
        "span_name": "mistralai.chat.stream_async",
        "streaming": True,
        "is_async": True,
    },
    {
        "module": "embeddings",
        "object": "Embeddings",
        "method": "create",
        "span_name": "mistralai.embeddings",
        "streaming": False,
        "is_async": False,
    },
]


# The exported OpenTelemetry scope name is a wire contract -- dashboards and
# backend queries key off it -- so it is pinned here rather than derived from
# ``__name__``, which would silently change the moment this file moves.
_TRACER_NAME = "netra.instrumentation.mistralai"


def _client_package() -> str:
    """Return the package that holds the client's modules.

    Newer releases moved them from ``mistralai`` to ``mistralai.client``. The modules are
    checked rather than the version, because the move did not come with a major release.

    Raises:
        ImportError: If the installed SDK has neither layout.
    """
    for package in ("mistralai", "mistralai.client"):
        try:
            import_module(f"{package}.chat")
        except ImportError:
            continue
        return package
    raise ImportError("no chat API found in the installed mistralai package")


def _field(value: Any, name: str) -> Any:
    """Read ``name`` from a dict or an SDK model object."""
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def should_send_prompts() -> bool:
    return is_content_capture_enabled()


def _set_span_attribute(span: Any, name: str, value: Any) -> None:
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


@dont_throw
def _set_input_attributes(
    span: Any, llm_request_type: LLMRequestTypeValues, to_wrap: Dict[str, Any], kwargs: dict[str, Any]
) -> None:
    _set_span_attribute(span, SpanAttributes.LLM_REQUEST_MODEL, kwargs.get("model"))
    _set_span_attribute(
        span,
        SpanAttributes.LLM_IS_STREAMING,
        to_wrap.get("streaming"),
    )

    if should_send_prompts():
        if llm_request_type == LLMRequestTypeValues.CHAT:
            messages = kwargs.get("messages", [])
            entries = []
            for message in messages:
                role = _field(message, "role") or "user"
                if content := _field(message, "content"):
                    entry = {"role": role, "content": content_text(content)}
                    if role == "tool" and (tool_call_id := _field(message, "tool_call_id")):
                        entry["tool_call_id"] = tool_call_id
                    entries.append(entry)
                entries.extend(tool_call_entries(_field(message, "tool_calls")))
            if entries:
                span.set_attribute("input", build_messages(entries))
        else:
            input_data = kwargs.get("input") or kwargs.get("inputs")
            if isinstance(input_data, str):
                span.set_attribute("input", build_messages([{"role": "user", "content": input_data}]))
            elif isinstance(input_data, list):
                entries = [{"role": "user", "content": content_text(p)} for p in input_data]
                if entries:
                    span.set_attribute("input", build_messages(entries))


@dont_throw
def _set_response_attributes(span: Any, llm_request_type: LLMRequestTypeValues, response: Any) -> None:
    # Handle both object and dict response formats
    response_id = getattr(response, "id", None) or (response.get("id") if hasattr(response, "get") else None)
    _set_span_attribute(span, GEN_AI_RESPONSE_ID, response_id)

    if llm_request_type == LLMRequestTypeValues.EMBEDDING:
        return

    choices = getattr(response, "choices", None) or (response.get("choices", []) if hasattr(response, "get") else [])
    set_finish_reason(span, choices)
    if should_send_prompts():
        entries = []
        for choice in choices:
            if hasattr(choice, "finish_reason"):
                finish_reason = choice.finish_reason
            elif isinstance(choice, dict):
                finish_reason = choice.get("finish_reason")
            else:
                finish_reason = None

            if hasattr(choice, "message"):
                message = choice.message
            elif isinstance(choice, dict):
                message = choice.get("message", {})
            else:
                continue

            choice_entries = []
            if content := _field(message, "content"):
                choice_entries.append(
                    {"role": _field(message, "role") or "assistant", "content": content_text(content)}
                )
            choice_entries.extend(tool_call_entries(_field(message, "tool_calls")))
            # finish_reason belongs to the choice; record it on the choice's last entry.
            if choice_entries and finish_reason:
                choice_entries[-1]["finish_reason"] = finish_reason
            entries.extend(choice_entries)
        if entries:
            span.set_attribute("output", build_messages(entries))

    # Handle model attribute
    if hasattr(response, "model"):
        model = response.model
        _set_span_attribute(span, SpanAttributes.LLM_RESPONSE_MODEL, model)

    # Handle usage information
    if getattr(response, "usage", None) is None:
        return

    usage = response.usage

    if hasattr(usage, "prompt_tokens"):
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens or 0
        total_tokens = usage.total_tokens
    else:
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)

    _set_span_attribute(
        span,
        SpanAttributes.LLM_USAGE_TOTAL_TOKENS,
        total_tokens,
    )
    _set_span_attribute(
        span,
        SpanAttributes.LLM_USAGE_COMPLETION_TOKENS,
        output_tokens,
    )
    _set_span_attribute(
        span,
        SpanAttributes.LLM_USAGE_PROMPT_TOKENS,
        input_tokens,
    )


def _delta_text(content: Any) -> str:
    """Return a streamed delta's text: a string as-is, or the text of its ``text`` chunks, leaving out thinking."""
    if isinstance(content, str):
        return content
    chunks = [model_as_dict(chunk) for chunk in content]
    return "".join(str(chunk.get("text") or "") for chunk in chunks if chunk.get("type") == "text")


class _MistralStream(BaseLLMStream):
    """Event handling for Mistral chat streams."""

    _chunk_event = None

    def __init__(self, span: Span, response: Any) -> None:
        super().__init__(span, response)
        self._self_reply = SimpleNamespace(id="", model="", choices=[], usage=None)
        # Streamed tool calls per choice, merged as they arrive (see merge_tool_call_deltas).
        self._self_tool_calls: Dict[int, Dict[str, Any]] = {}

    def _process_chunk(self, chunk: Any) -> None:
        data = getattr(chunk, "data", None)
        reply = self._self_reply
        for name in ("id", "model", "usage"):
            if value := getattr(data, name, None):
                setattr(reply, name, value)

        for idx, choice in enumerate(getattr(data, "choices", None) or []):
            if len(reply.choices) <= idx:
                message = SimpleNamespace(role="assistant", content="", tool_calls=None)
                reply.choices.append(SimpleNamespace(message=message, finish_reason=None))
            self._accumulate_mistral_choice(idx, choice)

    def _accumulate_mistral_choice(self, idx: int, choice: Any) -> None:
        collected = self._self_reply.choices[idx]
        if finish_reason := getattr(choice, "finish_reason", None):
            collected.finish_reason = finish_reason
            self._self_reply_complete = True
        delta = getattr(choice, "delta", None)
        if role := getattr(delta, "role", None):
            collected.message.role = role
        if text := _delta_text(getattr(delta, "content", None) or ""):
            self._record_first_token()
            collected.message.content += text
        if tool_calls := getattr(delta, "tool_calls", None):
            merge_tool_call_deltas(self._self_tool_calls.setdefault(idx, {}), tool_calls)

    def _apply_response_attributes(self) -> None:
        for idx, message in self._self_tool_calls.items():
            self._self_reply.choices[idx].message.tool_calls = ordered_tool_calls(message["tool_calls"])
        _set_response_attributes(self._self_span, LLMRequestTypeValues.CHAT, self._self_reply)

    def _output_text(self) -> str:
        return "".join(choice.message.content for choice in self._self_reply.choices)


class StreamingWrapper(_MistralStream, LLMStream):
    """Wrapper for a sync chat stream."""


class AsyncStreamingWrapper(_MistralStream, AsyncLLMStream):
    """Wrapper for an async chat stream."""


def _with_tracer_wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(tracer: Any, to_wrap: Dict[str, Any]) -> Callable[..., Any]:
        def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
            return func(tracer, to_wrap, wrapped, instance, args, kwargs)

        return wrapper

    return _with_tracer


def _llm_request_type_by_method(method_name: Optional[str]) -> LLMRequestTypeValues:
    if method_name in ["complete", "complete_async", "stream", "stream_async"]:
        return LLMRequestTypeValues.CHAT
    elif method_name == "create" and "embeddings" in method_name:
        return LLMRequestTypeValues.EMBEDDING
    else:
        return LLMRequestTypeValues.UNKNOWN


def _span_attributes(llm_request_type: LLMRequestTypeValues) -> Dict[str, str]:
    return {SpanAttributes.LLM_SYSTEM: "MistralAI", SpanAttributes.LLM_REQUEST_TYPE: llm_request_type.value}


@_with_tracer_wrapper
def _wrap(
    tracer: Any,
    to_wrap: Dict[str, Any],
    wrapped: Callable[..., Any],
    instance: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    """Instruments and calls every function defined in TO_WRAP."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return wrapped(*args, **kwargs)

    name = to_wrap["span_name"]
    llm_request_type = _llm_request_type_by_method(to_wrap.get("method"))
    attributes = _span_attributes(llm_request_type)
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        _set_input_attributes(span, llm_request_type, to_wrap, kwargs)

    def record_response(span: Span, response: Any) -> None:
        _set_response_attributes(span, llm_request_type, response)

    if not to_wrap.get("streaming"):
        return trace_call(tracer, name, attributes, call, record_request, record_response)
    return trace_stream(tracer, name, attributes, call, record_request, record_response, StreamingWrapper)


@_with_tracer_wrapper
async def _awrap(
    tracer: Any,
    to_wrap: Dict[str, Any],
    wrapped: Callable[..., Any],
    instance: Any,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    """Instruments and calls every async function defined in TO_WRAP."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return await wrapped(*args, **kwargs)

    name = to_wrap["span_name"]
    llm_request_type = _llm_request_type_by_method(to_wrap.get("method"))
    attributes = _span_attributes(llm_request_type)
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        _set_input_attributes(span, llm_request_type, to_wrap, kwargs)

    def record_response(span: Span, response: Any) -> None:
        _set_response_attributes(span, llm_request_type, response)

    if not to_wrap.get("streaming"):
        return await atrace_call(tracer, name, attributes, call, record_request, record_response)
    return await atrace_stream(tracer, name, attributes, call, record_request, record_response, AsyncStreamingWrapper)


class MistralAiInstrumentor(BaseInstrumentor):  # type: ignore[misc]
    """An instrumentor for Mistral AI's client library."""

    def __init__(self, exception_logger: Optional[Callable[[Exception], None]] = None) -> None:
        super().__init__()
        Config.exception_logger = exception_logger

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(_TRACER_NAME, __version__, tracer_provider)
        package = _client_package()
        for wrapped_method in WRAPPED_METHODS:
            module_name = f"{package}.{wrapped_method['module']}"
            object_name = wrapped_method.get("object")
            method_name = wrapped_method.get("method")
            is_async = wrapped_method.get("is_async")

            wrapper_func = _awrap if is_async else _wrap

            wrap_function_wrapper(
                module_name,
                f"{object_name}.{method_name}",
                wrapper_func(tracer, wrapped_method),
            )

    def _uninstrument(self, **kwargs: Any) -> None:
        package = _client_package()
        for wrapped_method in WRAPPED_METHODS:
            module_name = f"{package}.{wrapped_method['module']}"
            object_name = wrapped_method.get("object")
            method_name = wrapped_method.get("method")

            unwrap(
                f"{module_name}.{object_name}",
                method_name,
            )
