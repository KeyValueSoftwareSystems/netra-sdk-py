import time
from collections.abc import Awaitable
from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.openai.utils import (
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
    record_safely,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import model_as_dict
from netra.instrumentation.span_utils import record_span_timing

# Span names
CHAT_SPAN_NAME = "openai.chat"
EMBEDDING_SPAN_NAME = "openai.embedding"
RESPONSE_SPAN_NAME = "openai.response"
DECISION_SPAN_NAME = "openai.decision"


class _OpenAIStream(BaseLLMStream):
    """Chunk handling for Chat Completions chunks and Responses API events."""

    def _process_chunk(self, chunk: Any) -> None:
        chunk_dict = model_as_dict(chunk)
        self._accumulate_chat_chunk(chunk_dict)
        self._accumulate_response_event(chunk_dict)

    def _apply_response_attributes(self) -> None:
        set_response_attributes(self._self_span, self._self_complete_response)


class StreamingWrapper(_OpenAIStream, LLMStream):
    """Wrapper for streaming responses"""


class AsyncStreamingWrapper(_OpenAIStream, AsyncLLMStream):
    """Async wrapper for streaming responses"""


def _record_raw_stream(span: Span, response: Any) -> None:
    """Record an HTTP response whose stream the application reads itself. Its first token is still to come."""
    record_span_timing(span, LLM_RESPONSE_DURATION)
    set_response_attributes(span, model_as_dict(response))


def _record_response(span: Span, response: Any) -> None:
    """Record a complete response and its timings."""
    end_time = time.time()
    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
    set_response_attributes(span, model_as_dict(response))


def _trace_call(
    tracer: Tracer,
    span_name: str,
    operation_type: str,
    wrapped: Callable[..., Any],
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
) -> Any:
    """Run an OpenAI call inside a span that covers its stream too, if it returns one."""
    attributes = {"llm.request.type": operation_type}
    call = partial(wrapped, *args, **kwargs)

    def record_request(span: Span) -> None:
        set_request_attributes(span, kwargs, operation_type)

    if not kwargs.get("stream"):
        return trace_call(tracer, span_name, attributes, call, record_request, _record_response)

    def wrap(span: Span, response: Any) -> Any:
        return StreamingWrapper(span=span, response=response, request_kwargs=kwargs)

    return trace_stream(tracer, span_name, attributes, call, record_request, _record_raw_stream, wrap)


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

    if not kwargs.get("stream"):
        return await atrace_call(tracer, span_name, attributes, call, record_request, _record_response)

    def wrap(span: Span, response: Any) -> Any:
        return AsyncStreamingWrapper(span=span, response=response, request_kwargs=kwargs)

    return await atrace_stream(tracer, span_name, attributes, call, record_request, _record_raw_stream, wrap)


def chat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for chat completions"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, CHAT_SPAN_NAME, "chat", wrapped, args, kwargs)

    return wrapper


def achat_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for chat completions"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, CHAT_SPAN_NAME, "chat", wrapped, args, kwargs)

    return wrapper


def _end_helper_stream(manager: Any, exc: Optional[BaseException]) -> None:
    """End the span of the stream that a ``.stream()`` helper has read, if it is still open."""
    for name, helper_stream in vars(manager).items():
        stream = getattr(helper_stream, "_raw_stream", None) if name.endswith("__stream") else None
        if isinstance(stream, BaseLLMStream):
            stream._finalize_span(exc)


def stream_helper_exit_wrapper(
    wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Any:
    """Wrapper for leaving the ``with`` block of a ``.stream()`` helper.

    The helper closes the HTTP response itself, so its stream does not notice how the block ended.
    """
    try:
        return wrapped(*args, **kwargs)
    finally:
        record_safely(_end_helper_stream, instance, args[1] if len(args) > 1 else None)


async def astream_helper_exit_wrapper(
    wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
) -> Any:
    """Async version of :func:`stream_helper_exit_wrapper`."""
    try:
        return await wrapped(*args, **kwargs)
    finally:
        record_safely(_end_helper_stream, instance, args[1] if len(args) > 1 else None)


def embeddings_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for embeddings"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, EMBEDDING_SPAN_NAME, "embedding", wrapped, args, kwargs)

    return wrapper


def aembeddings_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for embeddings"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, EMBEDDING_SPAN_NAME, "embedding", wrapped, args, kwargs)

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


def decisions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for decisions.create (Decisions API), which has no streaming mode"""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return _trace_call(tracer, DECISION_SPAN_NAME, "decision", wrapped, args, kwargs)

    return wrapper


def adecisions_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for decisions.create (Decisions API)"""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await _atrace_call(tracer, DECISION_SPAN_NAME, "decision", wrapped, args, kwargs)

    return wrapper
