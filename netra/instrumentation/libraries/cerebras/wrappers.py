import time
from functools import partial
from typing import Any, Awaitable, Callable, Dict, Tuple

from opentelemetry.semconv_ai import LLMRequestTypeValues
from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.cerebras.utils import (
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

CHAT_SPAN_NAME = "cerebras.chat.completions"
COMPLETION_SPAN_NAME = "cerebras.completions"


def _detect_streaming(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
    is_streaming = bool(kwargs.get("stream", False))
    try:
        if not is_streaming and args:
            last_pos = args[-1]
            if isinstance(last_pos, bool):
                is_streaming = is_streaming or last_pos is True
    except Exception:
        pass
    return is_streaming


class _CerebrasStream(BaseLLMStream):
    """Chunk handling for Cerebras chat and text completion streams."""

    def _process_chunk(self, chunk: Any) -> None:
        self._accumulate_chat_chunk(model_as_dict(chunk))

    def _apply_response_attributes(self) -> None:
        set_response_attributes(self._self_span, self._self_complete_response)


class StreamingWrapper(_CerebrasStream, LLMStream):
    """Wrapper for streaming responses"""


class AsyncStreamingWrapper(_CerebrasStream, AsyncLLMStream):
    """Async wrapper for streaming responses"""


def _record_raw_stream(span: Span, response: Any) -> None:
    """Record an HTTP response whose stream the application reads itself. Its first token is still to come."""
    record_span_timing(span, LLM_RESPONSE_DURATION)
    set_response_attributes(span, response)


def _record_response(span: Span, response: Any) -> None:
    """Record a complete response and its timings."""
    end_time = time.time()
    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
    set_response_attributes(span, response)


def _sync_wrapper(tracer: Tracer, span_name: str, request_type: LLMRequestTypeValues) -> Callable[..., Any]:
    """Build the wrapper of a sync method."""
    attributes = {"gen_ai.system": "Cerebras", "llm.request.type": request_type.value}

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        call = partial(wrapped, *args, **kwargs)

        def record_request(span: Span) -> None:
            set_request_attributes(span, request_type, kwargs)

        def wrap(span: Span, response: Any) -> Any:
            return StreamingWrapper(span=span, response=response, request_kwargs=kwargs)

        if not _detect_streaming(args, kwargs):
            return trace_call(tracer, span_name, attributes, call, record_request, _record_response)
        return trace_stream(tracer, span_name, attributes, call, record_request, _record_raw_stream, wrap)

    return wrapper


def _async_wrapper(tracer: Tracer, span_name: str, request_type: LLMRequestTypeValues) -> Callable[..., Any]:
    """Build the wrapper of an async method."""
    attributes = {"llm.request.type": request_type.value}

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        call = partial(wrapped, *args, **kwargs)

        def record_request(span: Span) -> None:
            set_request_attributes(span, request_type, kwargs)

        def wrap(span: Span, response: Any) -> Any:
            return AsyncStreamingWrapper(span=span, response=response, request_kwargs=kwargs)

        if not _detect_streaming(args, kwargs):
            return await atrace_call(tracer, span_name, attributes, call, record_request, _record_response)
        return await atrace_stream(tracer, span_name, attributes, call, record_request, _record_raw_stream, wrap)

    return wrapper


def chat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for chat completions"""
    return _sync_wrapper(tracer, CHAT_SPAN_NAME, LLMRequestTypeValues.CHAT)


def achat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for chat completions"""
    return _async_wrapper(tracer, CHAT_SPAN_NAME, LLMRequestTypeValues.CHAT)


def completions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for text completions"""
    return _sync_wrapper(tracer, COMPLETION_SPAN_NAME, LLMRequestTypeValues.COMPLETION)


def acompletions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for text completions"""
    return _async_wrapper(tracer, COMPLETION_SPAN_NAME, LLMRequestTypeValues.COMPLETION)
