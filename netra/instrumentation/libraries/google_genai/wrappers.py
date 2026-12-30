import time
from functools import partial
from typing import Any, Callable, Dict, Mapping, Tuple

from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.google_genai.utils import (
    set_decision_request_attributes,
    set_decision_response_attributes,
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
from netra.instrumentation.span_utils import record_span_timing

CONTENT_SPAN_NAME = "genai.generate_content"
CONTENT_STREAM_SPAN_NAME = "genai.generate_content_stream"
IMAGES_SPAN_NAME = "genai.generate_images"
VIDEOS_SPAN_NAME = "genai.generate_videos"
DECISION_SPAN_NAME = "genai.decision"
GEN_AI_RESPONSE_DURATION = "gen_ai.response.duration"

_CONTENT_ATTRIBUTES = {"gen_ai.system": "Gemini", "llm.request.type": "completion"}
_DECISION_ATTRIBUTES = {"gen_ai.system": "Gemini", "llm.request.type": "decision"}
_IMAGE_ATTRIBUTES = {"gen_ai.system": "Gemini", "gen_ai.type": "image"}
_VIDEO_ATTRIBUTES = {"gen_ai.system": "Gemini", "gen_ai.type": "video"}


# ``CONTINUATION`` asks the caller to request the rest of the reply.
_NON_FINAL_FINISH_REASONS = ("CONTINUATION", "FINISH_REASON_UNSPECIFIED")


def _is_finished(candidate: Any) -> bool:
    """Return whether the reply is complete: Gemini leaves the finish reason empty until then."""
    reason = getattr(candidate, "finish_reason", None)
    return bool(reason) and getattr(reason, "value", reason) not in _NON_FINAL_FINISH_REASONS


class _GeminiStream(BaseLLMStream):
    """Chunk handling for Gemini content streams."""

    def __init__(self, span: Span, response: Any) -> None:
        super().__init__(span, response)
        self._self_buffer: Dict[str, Any] = {"chunk": None, "content": "", "function_calls": []}

    def _process_chunk(self, chunk: Any) -> None:
        self._self_buffer["chunk"] = chunk
        if any(_is_finished(candidate) for candidate in getattr(chunk, "candidates", None) or []):
            self._self_reply_complete = True
        text = getattr(chunk, "text", None)
        if isinstance(text, str) and text:
            self._record_first_token()
            self._self_buffer["content"] += text
        # Gemini streams each function call whole, in one chunk.
        if isinstance(function_calls := getattr(chunk, "function_calls", None), list):
            self._self_buffer["function_calls"].extend(function_calls)

    def _apply_response_attributes(self) -> None:
        set_response_attributes(self._self_span, self._self_buffer)

    def _output_text(self) -> str:
        return str(self._self_buffer["content"])


class StreamingWrapper(_GeminiStream, LLMStream):
    """Wrapper for a sync content stream."""


class AsyncStreamingWrapper(_GeminiStream, AsyncLLMStream):
    """Wrapper for an async content stream."""


def _record_timings(span: Span) -> None:
    end_time = time.time()
    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)


def _record_content(span: Span, response: Any) -> None:
    _record_timings(span)
    set_response_attributes(span, response)


def _record_decision(span: Span, response: Any) -> None:
    _record_timings(span)
    set_decision_response_attributes(span, response)


def _record_media(span: Span, response: Any) -> None:
    record_span_timing(span, GEN_AI_RESPONSE_DURATION)
    set_response_attributes(span, response)


def _record_decision_request(span: Span, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    set_decision_request_attributes(span, kwargs)


def _record_request(span: Span, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
    set_request_attributes(span, args, kwargs)


def _call_wrapper(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    record_response: Callable[[Span, Any], None],
    record_request: Callable[[Span, Tuple[Any, ...], Dict[str, Any]], None] = _record_request,
) -> Callable[..., Any]:
    """Return a wrapper that runs a sync method inside one span."""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_call(
            tracer,
            span_name,
            attributes,
            partial(wrapped, *args, **kwargs),
            lambda span: record_request(span, args, kwargs),
            record_response,
        )

    return wrapper


def _acall_wrapper(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    record_response: Callable[[Span, Any], None],
    record_request: Callable[[Span, Tuple[Any, ...], Dict[str, Any]], None] = _record_request,
) -> Callable[..., Any]:
    """Return a wrapper that runs an async method inside one span."""

    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_call(
            tracer,
            span_name,
            attributes,
            partial(wrapped, *args, **kwargs),
            lambda span: record_request(span, args, kwargs),
            record_response,
        )

    return wrapper


def content_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _call_wrapper(tracer, CONTENT_SPAN_NAME, _CONTENT_ATTRIBUTES, _record_content)


def acontent_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _acall_wrapper(tracer, CONTENT_SPAN_NAME, _CONTENT_ATTRIBUTES, _record_content)


def decisions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for ``decisions.create`` (Gemini Decisions API).

    The Decisions API has no streaming mode, so the whole call is one span.
    """
    return _call_wrapper(tracer, DECISION_SPAN_NAME, _DECISION_ATTRIBUTES, _record_decision, _record_decision_request)


def adecisions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for ``decisions.create`` (Gemini Decisions API)."""
    return _acall_wrapper(tracer, DECISION_SPAN_NAME, _DECISION_ATTRIBUTES, _record_decision, _record_decision_request)


def images_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _call_wrapper(tracer, IMAGES_SPAN_NAME, _IMAGE_ATTRIBUTES, _record_media)


def aimages_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _acall_wrapper(tracer, IMAGES_SPAN_NAME, _IMAGE_ATTRIBUTES, _record_media)


def videos_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _call_wrapper(tracer, VIDEOS_SPAN_NAME, _VIDEO_ATTRIBUTES, _record_media)


def avideos_wrapper(tracer: Tracer) -> Callable[..., Any]:
    return _acall_wrapper(tracer, VIDEOS_SPAN_NAME, _VIDEO_ATTRIBUTES, _record_media)


def content_stream_wrapper(tracer: Tracer) -> Callable[..., Any]:
    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_stream(
            tracer,
            CONTENT_STREAM_SPAN_NAME,
            _CONTENT_ATTRIBUTES,
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, args, kwargs),
            _record_content,
            StreamingWrapper,
        )

    return wrapper


def acontent_stream_wrapper(tracer: Tracer) -> Callable[..., Any]:
    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_stream(
            tracer,
            CONTENT_STREAM_SPAN_NAME,
            _CONTENT_ATTRIBUTES,
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, args, kwargs),
            _record_content,
            AsyncStreamingWrapper,
        )

    return wrapper
