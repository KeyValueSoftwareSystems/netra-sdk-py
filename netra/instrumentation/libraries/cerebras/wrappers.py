import time
from typing import Any, AsyncIterator, Callable, Dict, Iterator, Tuple

from opentelemetry import context as context_api
from opentelemetry.semconv_ai import LLMRequestTypeValues
from opentelemetry.trace import Span, SpanKind, Tracer, set_span_in_context
from opentelemetry.trace.status import Status, StatusCode
from wrapt import ObjectProxy

from netra.instrumentation.libraries.cerebras.utils import (
    set_request_attributes,
    set_response_attributes,
    should_suppress_instrumentation,
)
from netra.instrumentation.message_builder import merge_tool_call_deltas, model_as_dict, order_tool_calls
from netra.instrumentation.span_utils import record_span_timing
from netra.netra_logger import get_logger

logger = get_logger(__name__)

CHAT_SPAN_NAME = "cerebras.chat.completions"
COMPLETION_SPAN_NAME = "cerebras.completions"
TIME_TO_FIRST_TOKEN = "gen_ai.performance.time_to_first_token"
RELATIVE_TIME_TO_FIRST_TOKEN = "gen_ai.performance.relative_time_to_first_token"
LLM_RESPONSE_DURATION = "llm.response.duration"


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


class StreamingWrapper(ObjectProxy):  # type: ignore[misc]
    """Wrapper for streaming responses"""

    _netra_stream_wrapper = True

    def __init__(self, span: Span, response: Iterator[Any], request_kwargs: Dict[str, Any]) -> None:
        super().__init__(response)
        self._span = span
        self._request_kwargs = request_kwargs
        self._complete_response: Dict[str, Any] = {"choices": [], "model": ""}
        self._first_content_recorded: bool = False

    def _is_chat(self) -> bool:
        """Determine if the request is a chat request."""
        return isinstance(self._request_kwargs, dict) and "messages" in self._request_kwargs

    def _ensure_choice(self, index: int) -> None:
        """Ensure choices list has an entry at index."""
        while len(self._complete_response["choices"]) <= index:
            if self._is_chat():
                self._complete_response["choices"].append({"message": {"role": "assistant", "content": ""}})
            else:
                self._complete_response["choices"].append({"text": ""})

    def _extract_content_text(self) -> str:
        """Extract the plain text content from the accumulated response."""
        parts = []
        for choice in self._complete_response.get("choices", []):
            msg = choice.get("message", {})
            if content := msg.get("content"):
                parts.append(content)
        return "".join(parts)

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        try:
            chunk = self.__wrapped__.__next__()
            self._process_chunk(chunk)
            return chunk
        except StopIteration:
            self._finalize_span()
            raise

    def _process_chunk(self, chunk: Any) -> None:
        """Process streaming chunk"""
        chunk_dict = model_as_dict(chunk)

        if chunk_dict.get("model"):
            self._complete_response["model"] = chunk_dict["model"]

        choices = chunk_dict.get("choices") or []

        if isinstance(choices, list):
            for choice in choices:
                index = int(choice.get("index", 0))
                self._ensure_choice(index)
                delta = choice.get("delta") or {}
                content_piece = None
                if isinstance(delta, dict) and delta.get("content"):
                    content_piece = str(delta.get("content", ""))
                    if content_piece and not self._first_content_recorded:
                        self._first_content_recorded = True
                        first_token_time = time.time()
                        record_span_timing(
                            self._span, TIME_TO_FIRST_TOKEN, first_token_time, record_event_timestamp=True
                        )
                        record_span_timing(
                            self._span, RELATIVE_TIME_TO_FIRST_TOKEN, first_token_time, use_root_span=True
                        )
                    self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    self._complete_response["choices"][index]["message"]["content"] += content_piece
                elif choice.get("text"):
                    content_piece = str(choice.get("text", ""))
                    if content_piece and not self._first_content_recorded:
                        self._first_content_recorded = True
                        first_token_time = time.time()
                        record_span_timing(
                            self._span, TIME_TO_FIRST_TOKEN, first_token_time, record_event_timestamp=True
                        )
                        record_span_timing(
                            self._span, RELATIVE_TIME_TO_FIRST_TOKEN, first_token_time, use_root_span=True
                        )
                    self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    self._complete_response["choices"][index]["message"]["content"] += content_piece

                if isinstance(delta, dict) and delta.get("tool_calls"):
                    message = self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    merge_tool_call_deltas(message, delta["tool_calls"])

                if choice.get("finish_reason"):
                    self._complete_response["choices"][index]["finish_reason"] = choice.get("finish_reason")

        if chunk_dict.get("usage") and isinstance(chunk_dict["usage"], dict):
            self._complete_response["usage"] = chunk_dict["usage"]

        self._span.add_event("llm.content.completion.chunk")

    def _finalize_span(self) -> None:
        """Finalize span when streaming is complete"""
        record_span_timing(self._span, LLM_RESPONSE_DURATION)
        order_tool_calls(self._complete_response.get("choices"))
        set_response_attributes(self._span, self._complete_response)
        self._netra_output = self._extract_content_text()
        self._span.set_status(Status(StatusCode.OK))
        self._span.end()


class AsyncStreamingWrapper(ObjectProxy):  # type: ignore[misc]
    """Async wrapper for streaming responses"""

    _netra_stream_wrapper = True

    def __init__(self, span: Span, response: AsyncIterator[Any], request_kwargs: Dict[str, Any]) -> None:
        super().__init__(response)
        self._span = span
        self._request_kwargs = request_kwargs
        self._complete_response: Dict[str, Any] = {"choices": [], "model": ""}
        self._first_content_recorded: bool = False

    def _is_chat(self) -> bool:
        """Determine if the request is a chat request."""
        return isinstance(self._request_kwargs, dict) and "messages" in self._request_kwargs

    def _ensure_choice(self, index: int) -> None:
        """Ensure choices list has an entry at index."""
        while len(self._complete_response["choices"]) <= index:
            if self._is_chat():
                self._complete_response["choices"].append({"message": {"role": "assistant", "content": ""}})
            else:
                self._complete_response["choices"].append({"text": ""})

    def _extract_content_text(self) -> str:
        """Extract the plain text content from the accumulated response."""
        parts = []
        for choice in self._complete_response.get("choices", []):
            msg = choice.get("message", {})
            if content := msg.get("content"):
                parts.append(content)
        return "".join(parts)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        try:
            chunk = await self.__wrapped__.__anext__()
            self._process_chunk(chunk)
            return chunk
        except StopAsyncIteration:
            self._finalize_span()
            raise

    def _process_chunk(self, chunk: Any) -> None:
        """Process streaming chunk"""
        chunk_dict = model_as_dict(chunk)

        if chunk_dict.get("model"):
            self._complete_response["model"] = chunk_dict["model"]

        choices = chunk_dict.get("choices") or []

        # Completion API
        if isinstance(choices, list):
            for choice in choices:
                index = int(choice.get("index", 0))
                self._ensure_choice(index)
                delta = choice.get("delta") or {}
                content_piece = None
                if isinstance(delta, dict) and delta.get("content"):
                    content_piece = str(delta.get("content", ""))
                    if content_piece and not self._first_content_recorded:
                        self._first_content_recorded = True
                        first_token_time = time.time()
                        record_span_timing(
                            self._span, TIME_TO_FIRST_TOKEN, first_token_time, record_event_timestamp=True
                        )
                        record_span_timing(
                            self._span, RELATIVE_TIME_TO_FIRST_TOKEN, first_token_time, use_root_span=True
                        )
                    self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    self._complete_response["choices"][index]["message"]["content"] += content_piece

                elif choice.get("text"):
                    content_piece = str(choice.get("text", ""))
                    if content_piece and not self._first_content_recorded:
                        self._first_content_recorded = True
                        first_token_time = time.time()
                        record_span_timing(
                            self._span, TIME_TO_FIRST_TOKEN, first_token_time, record_event_timestamp=True
                        )
                        record_span_timing(
                            self._span, RELATIVE_TIME_TO_FIRST_TOKEN, first_token_time, use_root_span=True
                        )
                    self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    self._complete_response["choices"][index]["message"]["content"] += content_piece

                if isinstance(delta, dict) and delta.get("tool_calls"):
                    message = self._complete_response["choices"][index].setdefault(
                        "message", {"role": "assistant", "content": ""}
                    )
                    merge_tool_call_deltas(message, delta["tool_calls"])

                if choice.get("finish_reason"):
                    self._complete_response["choices"][index]["finish_reason"] = choice.get("finish_reason")

        if chunk_dict.get("usage") and isinstance(chunk_dict["usage"], dict):
            self._complete_response["usage"] = chunk_dict["usage"]

        self._span.add_event("llm.content.completion.chunk")

    def _finalize_span(self) -> None:
        """Finalize span when streaming is complete"""
        record_span_timing(self._span, LLM_RESPONSE_DURATION)
        order_tool_calls(self._complete_response.get("choices"))
        set_response_attributes(self._span, self._complete_response)
        self._netra_output = self._extract_content_text()
        self._span.set_status(Status(StatusCode.OK))
        self._span.end()


def chat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        is_streaming = _detect_streaming(args, kwargs)
        if is_streaming:
            span = tracer.start_span(
                CHAT_SPAN_NAME,
                kind=SpanKind.CLIENT,
                attributes={"gen_ai.system": "Cerebras", "llm.request.type": "chat"},
            )
            try:
                ctx = context_api.attach(set_span_in_context(span))
                set_request_attributes(span, LLMRequestTypeValues.CHAT, kwargs)
                response = wrapped(*args, **kwargs)
                return StreamingWrapper(span=span, response=response, request_kwargs=kwargs)
            except Exception as e:
                logger.error("netra.instrumentation.libraries.cerebras: %s", e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
            finally:
                context_api.detach(ctx)

        else:
            with tracer.start_as_current_span(
                CHAT_SPAN_NAME,
                kind=SpanKind.CLIENT,
                attributes={"gen_ai.system": "Cerebras", "llm.request.type": "chat"},
            ) as span:
                try:
                    set_request_attributes(span, LLMRequestTypeValues.CHAT, kwargs)
                    response = wrapped(*args, **kwargs)
                    end_time = time.time()
                    set_response_attributes(span, response)
                    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
                    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
                    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
                    span.set_status(Status(StatusCode.OK))
                    return response
                except Exception as e:
                    logger.error("netra.instrumentation.libraries.cerebras: %s", e)
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

    return wrapper


def achat_wrapper(tracer: Tracer) -> Callable[..., Any]:
    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        is_streaming = _detect_streaming(args, kwargs)
        if is_streaming:
            span = tracer.start_span(CHAT_SPAN_NAME, kind=SpanKind.CLIENT, attributes={"llm.request.type": "chat"})
            try:
                ctx = context_api.attach(set_span_in_context(span))
                set_request_attributes(span, LLMRequestTypeValues.CHAT, kwargs)
                response = await wrapped(*args, **kwargs)
                return AsyncStreamingWrapper(span=span, response=response, request_kwargs=kwargs)
            except Exception as e:
                logger.error("netra.instrumentation.libraries.cerebras: %s", e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
            finally:
                context_api.detach(ctx)
        else:
            with tracer.start_as_current_span(
                CHAT_SPAN_NAME, kind=SpanKind.CLIENT, attributes={"llm.request.type": "chat"}
            ) as span:
                try:
                    set_request_attributes(span, LLMRequestTypeValues.CHAT, kwargs)
                    response = await wrapped(*args, **kwargs)
                    end_time = time.time()
                    set_response_attributes(span, response)
                    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
                    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
                    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
                    span.set_status(Status(StatusCode.OK))
                    return response
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    raise

    return wrapper


def completions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        is_streaming = _detect_streaming(args, kwargs)
        if is_streaming:
            span = tracer.start_span(
                COMPLETION_SPAN_NAME,
                kind=SpanKind.CLIENT,
                attributes={"gen_ai.system": "Cerebras", "llm.request.type": "completion"},
            )
            try:
                ctx = context_api.attach(set_span_in_context(span))
                set_request_attributes(span, LLMRequestTypeValues.COMPLETION, kwargs)
                response = wrapped(*args, **kwargs)
                return StreamingWrapper(
                    span=span,
                    response=response,
                    request_kwargs=kwargs,
                )
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
            finally:
                context_api.detach(ctx)
        else:
            with tracer.start_as_current_span(
                COMPLETION_SPAN_NAME,
                kind=SpanKind.CLIENT,
                attributes={"gen_ai.system": "Cerebras", "llm.request.type": "completion"},
            ) as span:
                try:
                    set_request_attributes(span, LLMRequestTypeValues.COMPLETION, kwargs)
                    response = wrapped(*args, **kwargs)
                    end_time = time.time()
                    set_response_attributes(span, response)
                    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
                    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
                    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
                    span.set_status(Status(StatusCode.OK))
                    return response
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

    return wrapper


def acompletions_wrapper(tracer: Tracer) -> Callable[..., Any]:
    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        is_streaming = _detect_streaming(args, kwargs)
        if is_streaming:
            span = tracer.start_span(
                COMPLETION_SPAN_NAME, kind=SpanKind.CLIENT, attributes={"llm.request.type": "completion"}
            )
            try:
                ctx = context_api.attach(set_span_in_context(span))
                set_request_attributes(span, LLMRequestTypeValues.COMPLETION, kwargs)
                response = await wrapped(*args, **kwargs)
                return AsyncStreamingWrapper(
                    span=span,
                    response=response,
                    request_kwargs=kwargs,
                )
            except Exception as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.record_exception(e)
                raise
            finally:
                context_api.detach(ctx)
        else:
            with tracer.start_as_current_span(
                COMPLETION_SPAN_NAME, kind=SpanKind.CLIENT, attributes={"llm.request.type": "completion"}
            ) as span:
                try:
                    set_request_attributes(span, LLMRequestTypeValues.COMPLETION, kwargs)
                    response = await wrapped(*args, **kwargs)
                    end_time = time.time()
                    set_response_attributes(span, response)
                    record_span_timing(span, LLM_RESPONSE_DURATION, end_time)
                    record_span_timing(span, TIME_TO_FIRST_TOKEN, end_time, record_event_timestamp=True)
                    record_span_timing(span, RELATIVE_TIME_TO_FIRST_TOKEN, end_time, use_root_span=True)
                    span.set_status(Status(StatusCode.OK))
                    return response
                except Exception as e:
                    span.set_status(Status(StatusCode.ERROR, str(e)))
                    span.record_exception(e)
                    raise

    return wrapper
