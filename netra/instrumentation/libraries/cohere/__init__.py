from functools import partial
from typing import Any, Collection, Dict, List, Optional

from opentelemetry import context as context_api
from opentelemetry.instrumentation.cohere.config import Config
from opentelemetry.instrumentation.cohere.utils import dont_throw
from opentelemetry.instrumentation.cohere.version import __version__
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
from opentelemetry.trace import Span, Tracer, get_tracer
from wrapt import wrap_function_wrapper

from netra.content_capture import is_content_capture_enabled
from netra.instrumentation.llm_common import (
    AsyncLLMStream,
    BaseLLMStream,
    LLMStream,
    atrace_call,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import build_messages, content_text
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_instruments = ("cohere >=5.8.0, <8",)  # The first release with ``ClientV2``

WRAPPED_METHODS = [
    {
        "object": "ClientV2",
        "method": "chat",
        "span_name": "cohere.chat",
    },
    {
        "object": "ClientV2",
        "method": "chat_stream",
        "span_name": "cohere.chat_stream",
    },
    {
        "object": "ClientV2",
        "method": "rerank",
        "span_name": "cohere.rerank",
    },
    {
        "object": "AsyncClientV2",
        "method": "chat",
        "span_name": "cohere.async.chat",
    },
    {
        "object": "AsyncClientV2",
        "method": "chat_stream",
        "span_name": "cohere.async.chat_stream",
    },
    {
        "object": "AsyncClientV2",
        "method": "rerank",
        "span_name": "cohere.async.rerank",
    },
]


# The exported OpenTelemetry scope name is a wire contract -- dashboards and
# backend queries key off it -- so it is pinned here rather than derived from
# ``__name__``, which would silently change the moment this file moves.
_TRACER_NAME = "netra.instrumentation.cohere"


def should_send_prompts() -> bool:
    return is_content_capture_enabled()


def _set_span_attribute(span: Span, name: str, value: Any) -> None:
    if value is not None:
        if value != "":
            span.set_attribute(name, value)
    return


@dont_throw  # type: ignore[misc]
def _set_input_attributes(span: Span, llm_request_type: LLMRequestTypeValues, kwargs: Dict[str, Any]) -> None:
    _set_span_attribute(span, SpanAttributes.LLM_REQUEST_MODEL, kwargs.get("model"))
    _set_span_attribute(span, SpanAttributes.LLM_REQUEST_MAX_TOKENS, kwargs.get("max_tokens_to_sample"))
    _set_span_attribute(span, SpanAttributes.LLM_REQUEST_TEMPERATURE, kwargs.get("temperature"))
    _set_span_attribute(span, SpanAttributes.LLM_REQUEST_TOP_P, kwargs.get("top_p"))
    _set_span_attribute(span, SpanAttributes.LLM_FREQUENCY_PENALTY, kwargs.get("frequency_penalty"))
    _set_span_attribute(span, SpanAttributes.LLM_PRESENCE_PENALTY, kwargs.get("presence_penalty"))

    if should_send_prompts():
        entries = []
        if llm_request_type == LLMRequestTypeValues.COMPLETION:
            if prompt := kwargs.get("prompt"):
                entries.append({"role": "user", "content": prompt})
        elif llm_request_type == LLMRequestTypeValues.CHAT:
            messages = kwargs.get("messages")
            if messages:
                for message in messages:
                    if hasattr(message, "content"):
                        content = message.content
                        entries.append({"role": "user", "content": None if content is None else content_text(content)})
                    elif isinstance(message, dict):
                        role = message.get("role", "user")
                        content = message.get("content")
                        if content is not None:
                            entries.append({"role": role, "content": content_text(content)})
            elif msg := kwargs.get("message"):
                entries.append({"role": "user", "content": msg})
        elif llm_request_type == LLMRequestTypeValues.RERANK:
            for document in kwargs.get("documents", []):
                entries.append({"role": "system", "content": document})
            if query := kwargs.get("query"):
                entries.append({"role": "user", "content": query})

        if entries:
            span.set_attribute("input", build_messages(entries))

    return


def _set_span_chat_response(span: Span, response: Any) -> None:
    _set_span_attribute(span, GEN_AI_RESPONSE_ID, response.id)

    if should_send_prompts() and hasattr(response, "message") and hasattr(response.message, "content"):
        text_content = []
        for content_item in response.message.content or []:  # None when the reply only calls tools
            if hasattr(content_item, "text"):
                text_content.append(content_item.text)
        if text_content:
            span.set_attribute("output", build_messages([{"role": "assistant", "content": "\n".join(text_content)}]))

    if not hasattr(response, "usage") or response.usage is None:
        logger.debug("No usage information found in response")
        return

    logger.debug(f"Response usage object: {response.usage}")

    input_tokens = None
    output_tokens = None

    if hasattr(response.usage, "billed_units") and response.usage.billed_units is not None:
        logger.debug(f"Found billed_units: {response.usage.billed_units}")
        if (
            hasattr(response.usage.billed_units, "input_tokens")
            and response.usage.billed_units.input_tokens is not None
        ):
            input_tokens = int(float(response.usage.billed_units.input_tokens))
            logger.debug(f"Extracted input_tokens from billed_units: {input_tokens}")
        if (
            hasattr(response.usage.billed_units, "output_tokens")
            and response.usage.billed_units.output_tokens is not None
        ):
            output_tokens = int(float(response.usage.billed_units.output_tokens))
            logger.debug(f"Extracted output_tokens from billed_units: {output_tokens}")

    if input_tokens is not None:
        logger.debug(f"Setting {SpanAttributes.LLM_USAGE_PROMPT_TOKENS} to {input_tokens}")
        _set_span_attribute(span, SpanAttributes.LLM_USAGE_PROMPT_TOKENS, input_tokens)

    if output_tokens is not None:
        logger.debug(f"Setting {SpanAttributes.LLM_USAGE_COMPLETION_TOKENS} to {output_tokens}")
        _set_span_attribute(span, SpanAttributes.LLM_USAGE_COMPLETION_TOKENS, output_tokens)

    if input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
        logger.debug(f"Setting {SpanAttributes.LLM_USAGE_TOTAL_TOKENS} to {total_tokens}")
        _set_span_attribute(span, SpanAttributes.LLM_USAGE_TOTAL_TOKENS, total_tokens)
        logger.info(
            f"Successfully set token usage - Input: {input_tokens}, Output: {output_tokens}, Total: {total_tokens}"
        )
    else:
        logger.warning(f"Could not extract complete token usage - Input: {input_tokens}, Output: {output_tokens}")


def _set_span_generations_response(span: Span, response: Any) -> None:
    _set_span_attribute(span, GEN_AI_RESPONSE_ID, response.id)
    if not should_send_prompts():
        return
    if hasattr(response, "generations"):
        generations = response.generations  # Cohere v5
    else:
        generations = response  # Cohere v4

    entries = []
    for generation in generations:
        if generation.text:
            entry = {"role": "assistant", "content": generation.text}
            if generation_id := getattr(generation, "id", None):
                entry["id"] = generation_id
            entries.append(entry)
    if entries:
        span.set_attribute("output", build_messages(entries))


def _set_span_rerank_response(span: Span, response: Any) -> None:
    _set_span_attribute(span, GEN_AI_RESPONSE_ID, response.id)
    if not should_send_prompts():
        return
    entries = []
    for doc in response.results:
        content = f"Doc {doc.index}, Score: {doc.relevance_score}"
        if document := getattr(doc, "document", None):  # Missing from the results of the v2 API
            if hasattr(document, "text"):
                content += f"\n{document.text}"
            else:
                content += f"\n{document.get('text')}"
        entries.append({"role": "assistant", "content": content})
    if entries:
        span.set_attribute("output", build_messages(entries))


@dont_throw  # type: ignore[misc]
def _set_response_attributes(span: Span, llm_request_type: LLMRequestTypeValues, response: Any) -> None:
    if llm_request_type == LLMRequestTypeValues.CHAT:
        _set_span_chat_response(span, response)
    elif llm_request_type == LLMRequestTypeValues.COMPLETION:
        _set_span_generations_response(span, response)
    elif llm_request_type == LLMRequestTypeValues.RERANK:
        _set_span_rerank_response(span, response)


def _with_tracer_wrapper(func: Any) -> Any:
    """Helper for providing tracer for wrapper functions."""

    def _with_tracer(tracer: Tracer, to_wrap: Dict[str, str]) -> Any:
        def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
            return func(tracer, to_wrap, wrapped, instance, args, kwargs)

        return wrapper

    return _with_tracer


def _llm_request_type_by_method(method_name: Optional[str]) -> LLMRequestTypeValues:
    if method_name in ["chat", "chat_stream"]:
        return LLMRequestTypeValues.CHAT
    elif method_name == "generate":
        return LLMRequestTypeValues.COMPLETION
    elif method_name == "rerank":
        return LLMRequestTypeValues.RERANK
    else:
        return LLMRequestTypeValues.UNKNOWN


class _CohereStream(BaseLLMStream):
    """Event handling for Cohere chat streams."""

    _chunk_event = None

    def __init__(self, span: Span, response: Any) -> None:
        super().__init__(span, response)
        self._self_response_id: Optional[str] = None
        self._self_content_parts: List[str] = []
        self._self_usage: Any = None

    def _process_chunk(self, chunk: Any) -> None:
        event_type = getattr(chunk, "type", None)
        delta = getattr(chunk, "delta", None)
        if event_type == "message-start":
            self._self_response_id = getattr(chunk, "id", None)
        elif event_type == "content-delta":
            content = getattr(getattr(delta, "message", None), "content", None)
            if text := getattr(content, "text", None):
                self._record_first_token()
                self._self_content_parts.append(text)
        elif event_type == "message-end":
            self._self_reply_complete = True
            self._self_usage = getattr(delta, "usage", None)
            # Cohere reports a failed generation in its last event.
            if error := getattr(delta, "error", None):
                self._fail({"message": error})
            elif getattr(delta, "finish_reason", None) == "ERROR":
                self._fail({"code": "ERROR"})

    def _apply_response_attributes(self) -> None:
        span = self._self_span
        _set_span_attribute(span, GEN_AI_RESPONSE_ID, self._self_response_id)
        if should_send_prompts() and self._self_content_parts:
            span.set_attribute("output", build_messages([{"role": "assistant", "content": self._output_text()}]))

        billed_units = getattr(self._self_usage, "billed_units", None)
        input_tokens = getattr(billed_units, "input_tokens", None)
        output_tokens = getattr(billed_units, "output_tokens", None)
        if input_tokens is not None:
            span.set_attribute(SpanAttributes.LLM_USAGE_PROMPT_TOKENS, int(input_tokens))
        if output_tokens is not None:
            span.set_attribute(SpanAttributes.LLM_USAGE_COMPLETION_TOKENS, int(output_tokens))
        if input_tokens is not None and output_tokens is not None:
            span.set_attribute(SpanAttributes.LLM_USAGE_TOTAL_TOKENS, int(input_tokens) + int(output_tokens))

    def _output_text(self) -> str:
        return "".join(self._self_content_parts)


class StreamingWrapper(_CohereStream, LLMStream):
    """Wrapper for a sync chat stream."""


class AsyncStreamingWrapper(_CohereStream, AsyncLLMStream):
    """Wrapper for an async chat stream."""


def _span_attributes(llm_request_type: LLMRequestTypeValues) -> Dict[str, str]:
    return {SpanAttributes.LLM_SYSTEM: "Cohere", SpanAttributes.LLM_REQUEST_TYPE: llm_request_type.value}


@_with_tracer_wrapper
def _wrap(tracer: Tracer, to_wrap: Dict[str, str], wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    """Trace a sync method, or a ``chat_stream``: the async one also returns its stream without awaiting."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return wrapped(*args, **kwargs)

    llm_request_type = _llm_request_type_by_method(to_wrap["method"])
    attributes = _span_attributes(llm_request_type)
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        _set_input_attributes(span, llm_request_type, kwargs)

    def record_response(span: Span, response: Any) -> None:
        _set_response_attributes(span, llm_request_type, response)

    if to_wrap["method"] != "chat_stream":
        return trace_call(tracer, to_wrap["span_name"], attributes, call, record_request, record_response)
    wrap = AsyncStreamingWrapper if to_wrap["object"] == "AsyncClientV2" else StreamingWrapper
    return trace_stream(tracer, to_wrap["span_name"], attributes, call, record_request, record_response, wrap)


@_with_tracer_wrapper
async def _async_wrap(
    tracer: Tracer, to_wrap: Dict[str, str], wrapped: Any, instance: Any, args: Any, kwargs: Any
) -> Any:
    """Trace an async method that isn't a stream."""
    if context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) or context_api.get_value(
        SUPPRESS_LANGUAGE_MODEL_INSTRUMENTATION_KEY
    ):
        return await wrapped(*args, **kwargs)

    llm_request_type = _llm_request_type_by_method(to_wrap["method"])
    return await atrace_call(
        tracer,
        to_wrap["span_name"],
        _span_attributes(llm_request_type),
        partial(wrapped, *args, **kwargs),
        lambda span: _set_input_attributes(span, llm_request_type, kwargs),
        lambda span, response: _set_response_attributes(span, llm_request_type, response),
    )


class CohereInstrumentor(BaseInstrumentor):  # type: ignore
    """An instrumentor for Cohere's client library."""

    def __init__(self, exception_logger: Optional[Any] = None) -> None:
        super().__init__()
        Config.exception_logger = exception_logger

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(_TRACER_NAME, __version__, tracer_provider)
        for wrapped_method in WRAPPED_METHODS:
            wrap_object = wrapped_method.get("object")
            wrap_method = wrapped_method.get("method")

            # The async ``chat_stream`` returns an async generator, not an awaitable
            if wrap_object == "AsyncClientV2" and wrap_method != "chat_stream":
                wrap_function_wrapper(
                    "cohere",
                    f"{wrap_object}.{wrap_method}",
                    _async_wrap(tracer, wrapped_method),
                )
            else:
                wrap_function_wrapper(
                    "cohere",
                    f"{wrap_object}.{wrap_method}",
                    _wrap(tracer, wrapped_method),
                )

    def _uninstrument(self, **kwargs: Any) -> None:
        for wrapped_method in WRAPPED_METHODS:
            wrap_object = wrapped_method.get("object")
            unwrap(
                f"cohere.{wrap_object}",
                wrapped_method.get("method"),
            )
