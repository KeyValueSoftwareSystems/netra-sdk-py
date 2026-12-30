import time
from collections.abc import Awaitable
from functools import partial
from typing import Any, Callable, Dict, Tuple

from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.litellm.utils import (
    set_request_attributes,
    set_response_attributes,
    should_suppress_instrumentation,
)
from netra.instrumentation.llm_common import (
    LLM_RESPONSE_DURATION,
    RELATIVE_TIME_TO_FIRST_TOKEN,
    TIME_TO_FIRST_TOKEN,
    AsyncLLMStream,
    BaseLLMStream,
    LLMStream,
    atrace_call,
    atrace_stream,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import model_as_dict
from netra.instrumentation.span_utils import record_span_timing

COMPLETION_SPAN_NAME = "litellm.completion"
EMBEDDING_SPAN_NAME = "litellm.embedding"
IMAGE_GENERATION_SPAN_NAME = "litellm.image_generation"
RESPONSE_SPAN_NAME = "litellm.responses"

_CHAT_OPERATIONS = ("chat", "response")


class _LiteLLMStream(BaseLLMStream):
    """Chunk handling for ``completion`` chunks and ``responses`` events."""

    def _process_chunk(self, chunk: Any) -> None:
        chunk_dict = model_as_dict(chunk)
        self._accumulate_chat_chunk(chunk_dict)
        self._accumulate_response_event(chunk_dict)

    def _apply_response_attributes(self) -> None:
        set_response_attributes(self._self_span, self._self_complete_response)


class StreamingWrapper(_LiteLLMStream, LLMStream):
    """Wrapper for streaming responses"""


class AsyncStreamingWrapper(_LiteLLMStream, AsyncLLMStream):
    """Async wrapper for streaming responses"""


def is_streaming_response(response: Any) -> bool:
    """Check if response is a streaming response"""
    return hasattr(response, "__iter__") and not isinstance(response, (str, bytes, dict))


def _record_response(span: Span, response: Any) -> None:
    """Record a complete response and how long it took."""
    record_span_timing(span, LLM_RESPONSE_DURATION)
    set_response_attributes(span, model_as_dict(response))


def _record_chat_response(span: Span, response: Any) -> None:
    """Record a complete chat response, whose tokens all arrive when the call ends."""
    end_time = time.time()
    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
    _record_response(span, response)


def _trace_call(
    tracer: Tracer,
    span_name: str,
    operation_type: str,
    wrapped: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    """Run an LiteLLM call inside a span that covers its stream too, if it returns one."""
    attributes = {"llm.request.type": operation_type}
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        set_request_attributes(span, kwargs, operation_type)

    record_response = _record_chat_response if operation_type in _CHAT_OPERATIONS else _record_response
    if not kwargs.get("stream"):
        return trace_call(tracer, span_name, attributes, call, record_request, record_response)

    def wrap(span: Span, response: Any) -> Any:
        return StreamingWrapper(span=span, response=response, request_kwargs=kwargs)

    return trace_stream(tracer, span_name, attributes, call, record_request, record_response, wrap)


async def _atrace_call(
    tracer: Tracer,
    span_name: str,
    operation_type: str,
    wrapped: Callable[..., Awaitable[Any]],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    """Async version of :func:`_trace_call`."""
    attributes = {"llm.request.type": operation_type}
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        set_request_attributes(span, kwargs, operation_type)

    record_response = _record_chat_response if operation_type in _CHAT_OPERATIONS else _record_response
    if not kwargs.get("stream"):
        return await atrace_call(tracer, span_name, attributes, call, record_request, record_response)

    def wrap(span: Span, response: Any) -> Any:
        return AsyncStreamingWrapper(span=span, response=response, request_kwargs=kwargs)

    return await atrace_stream(tracer, span_name, attributes, call, record_request, record_response, wrap)


def completion_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for LiteLLM completion function"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, COMPLETION_SPAN_NAME, "chat", wrapped, args, kwargs)

    return wrapper


def acompletion_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for LiteLLM acompletion function"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, COMPLETION_SPAN_NAME, "chat", wrapped, args, kwargs)

    return wrapper


def responses_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for responses.create (new OpenAI API)"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, RESPONSE_SPAN_NAME, "response", wrapped, args, kwargs)

    return wrapper


def aresponses_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for responses.create (new OpenAI API)"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, RESPONSE_SPAN_NAME, "response", wrapped, args, kwargs)

    return wrapper


def embedding_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for LiteLLM embedding function"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, EMBEDDING_SPAN_NAME, "embedding", wrapped, args, kwargs)

    return wrapper


def aembedding_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for LiteLLM aembedding function"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, EMBEDDING_SPAN_NAME, "embedding", wrapped, args, kwargs)

    return wrapper


def image_generation_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for LiteLLM image_generation function"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, IMAGE_GENERATION_SPAN_NAME, "image_generation", wrapped, args, kwargs)

    return wrapper


def aimage_generation_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for LiteLLM aimage_generation function"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, IMAGE_GENERATION_SPAN_NAME, "image_generation", wrapped, args, kwargs)

    return wrapper
