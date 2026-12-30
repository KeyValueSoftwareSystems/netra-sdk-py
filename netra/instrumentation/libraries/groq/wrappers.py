import time
from functools import partial
from typing import Any, Awaitable, Callable, Dict, Tuple

from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.groq.utils import (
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

CHAT_SPAN_NAME = "groq.chat"

_SPAN_ATTRIBUTES = {"llm.request.type": "chat"}


class _GroqStream(BaseLLMStream):
    """Chunk handling for Groq chat streams."""

    def _process_chunk(self, chunk: Any) -> None:
        chunk_dict = model_as_dict(chunk)
        # Groq reports a stream's usage in ``x_groq`` on its last chunk.
        usage = chunk_dict.get("usage") or (chunk_dict.get("x_groq") or {}).get("usage")
        self._accumulate_chat_chunk({**chunk_dict, "usage": usage})

    def _apply_response_attributes(self) -> None:
        set_response_attributes(self._self_span, self._self_complete_response)


class StreamingWrapper(_GroqStream, LLMStream):
    """Wrapper for streaming responses (OpenAI-style)."""


class AsyncStreamingWrapper(_GroqStream, AsyncLLMStream):
    """Async wrapper for streaming responses (OpenAI-style)."""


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


def chat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for Groq chat completions (OpenAI-style)."""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        call = partial(wrapped, *args, **kwargs)

        def record_request(span: Span) -> None:
            set_request_attributes(span, kwargs, "chat")

        def wrap(span: Span, response: Any) -> Any:
            return StreamingWrapper(span=span, response=response, request_kwargs=kwargs)

        if not kwargs.get("stream"):
            return trace_call(tracer, CHAT_SPAN_NAME, _SPAN_ATTRIBUTES, call, record_request, _record_response)
        return trace_stream(tracer, CHAT_SPAN_NAME, _SPAN_ATTRIBUTES, call, record_request, _record_raw_stream, wrap)

    return wrapper


def achat_wrapper(tracer: Tracer) -> Callable[..., Awaitable[Any]]:
    """Async wrapper for Groq chat completions (OpenAI-style)."""

    async def wrapper(
        wrapped: Callable[..., Awaitable[Any]], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        call = partial(wrapped, *args, **kwargs)

        def record_request(span: Span) -> None:
            set_request_attributes(span, kwargs, "chat")

        def wrap(span: Span, response: Any) -> Any:
            return AsyncStreamingWrapper(span=span, response=response, request_kwargs=kwargs)

        if not kwargs.get("stream"):
            return await atrace_call(tracer, CHAT_SPAN_NAME, _SPAN_ATTRIBUTES, call, record_request, _record_response)
        return await atrace_stream(
            tracer, CHAT_SPAN_NAME, _SPAN_ATTRIBUTES, call, record_request, _record_raw_stream, wrap
        )

    return wrapper
