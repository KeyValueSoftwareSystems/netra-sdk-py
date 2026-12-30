from functools import partial
from typing import Any, Callable, Dict, Iterator, Literal, Optional, Tuple

from opentelemetry import context as context_api
from opentelemetry.trace import Span, SpanKind, Tracer, set_span_in_context
from wrapt import ObjectProxy

from netra.instrumentation.libraries.cartesia.utils import (
    set_request_attributes,
    set_response_attributes,
    should_suppress_instrumentation,
)
from netra.instrumentation.llm_common import (
    CANCELLED_ATTRIBUTE,
    AsyncLLMStream,
    BaseLLMStream,
    LLMStream,
    atrace_call,
    atrace_stream,
    record_failure,
    record_safely,
    to_jsonable,
    trace_call,
    trace_stream,
)
from netra.instrumentation.message_builder import build_messages
from netra.instrumentation.span_utils import record_span_timing, should_send_prompts
from netra.netra_logger import get_logger

logger = get_logger(__name__)

TTS_SPAN_NAME = "cartesia.tts"
STT_SPAN_NAME = "cartesia.stt"
VOICE_CHANGER_SPAN_NAME = "cartesia.voice_changer"
TTS_WEBSOCKET_SPAN_NAME = "cartesia.tts.websocket"
RESPONSE_DURATION = "cartesia.response.duration"

# Set while a ``send`` that has a span sends its request on the connection, which must not get another one
_IN_SEND_KEY = context_api.create_key("netra-cartesia-in-send")


class _CartesiaStream(BaseLLMStream):
    """What the wrappers of generated audio share. The chunks hold audio, with nothing to record."""

    _duration_attribute = RESPONSE_DURATION
    _chunk_event = None


class StreamingWrapper(_CartesiaStream, LLMStream):
    """Wrapper for a sync audio stream."""


class AsyncStreamingWrapper(_CartesiaStream, AsyncLLMStream):
    """Wrapper for an async audio stream."""


def _record_response(span: Span, response: Any) -> None:
    record_span_timing(span, RESPONSE_DURATION)
    set_response_attributes(span, response)


def _wrap_tts(
    tracer: Tracer,
    span_name: str,
) -> Callable[..., Any]:
    """
    Wrap the tts method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
        span_name: The name of the span to create.
    """

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_stream(
            tracer,
            span_name,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
            StreamingWrapper,
        )

    return wrapper


def _wrap_async(tracer: Tracer, span_name: str) -> Callable[..., Any]:
    """Async version of :func:`_wrap_tts`."""

    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_stream(
            tracer,
            span_name,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
            AsyncStreamingWrapper,
        )

    return wrapper


def tts_bytes_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the tts methods (bytes and stream) with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_tts(tracer, TTS_SPAN_NAME)


def stt_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the stt methods with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_tts(tracer, STT_SPAN_NAME)


def voice_changer_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the voice changer methods with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_tts(tracer, VOICE_CHANGER_SPAN_NAME)


def async_tts_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async version of :func:`tts_bytes_wrapper`."""
    return _wrap_async(tracer, TTS_SPAN_NAME)


def async_stt_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async version of :func:`stt_wrapper`."""
    return _wrap_async(tracer, STT_SPAN_NAME)


def async_voice_changer_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async version of :func:`voice_changer_wrapper`."""
    return _wrap_async(tracer, VOICE_CHANGER_SPAN_NAME)


class _WebSocketProxy(ObjectProxy):  # type: ignore[misc]
    """Proxy of a websocket whose span ends once: whichever of its ends comes first counts."""

    def __init__(self, websocket: Any, span: Span) -> None:
        super().__init__(websocket)
        self._self_span = span
        # Emptied by whoever ends the span: ``pop`` is atomic, so two threads can't both end it.
        self._self_open_span = [span]

    def _end_span(self, error: Any = None, is_abandoned: bool = False) -> None:
        try:
            span = self._self_open_span.pop()
        except IndexError:
            return
        try:
            record_safely(record_span_timing, span, RESPONSE_DURATION)
            if error is not None:
                record_failure(span, error)
            elif is_abandoned:
                span.set_attribute(CANCELLED_ATTRIBUTE, True)
        finally:
            span.end()

    def close(self) -> Any:
        """Close the websocket and end the span."""
        try:
            result = self.__wrapped__.close()
        except BaseException as e:
            self._end_span(e)
            raise
        self._end_span()
        return result

    def __del__(self) -> None:
        try:
            self._end_span(is_abandoned=True)
        except Exception:
            pass


class TtsWebSocketProxy(ObjectProxy):  # type: ignore[misc]
    """Proxy of a text-to-speech websocket of Cartesia 2.x, with a span for each request that it sends."""

    def __init__(self, websocket: Any, tracer: Tracer) -> None:
        super().__init__(websocket)
        self._self_tracer = tracer
        self._self_is_entered = False
        self._self_last_audio: Any = None

    def __enter__(self) -> "TtsWebSocketProxy":
        self._self_is_entered = True
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        try:
            self.__wrapped__.close()
        except Exception:
            logger.debug("Failed to close a Cartesia websocket", exc_info=True)
        if isinstance(self._self_last_audio, StreamingWrapper):
            self._self_last_audio._finalize_span(exc_val)
        self._self_is_entered, self._self_last_audio = False, None
        return False

    def send(self, *args: Any, **kwargs: Any) -> Any:
        audio = tts_ws_send_wrapper(self._self_tracer)(self.__wrapped__.send, self.__wrapped__, args, kwargs)
        if self._self_is_entered:
            # An exception in a loop over the audio drops it before the block is left with that
            # exception. Keeping the audio until then lets its span have the exception.
            self._self_last_audio = audio
        return audio


class SttWebsocketProxy(_WebSocketProxy):
    """Proxy for STT WebSocket to add instrumentation."""

    def receive(self) -> Iterator[Dict[str, Any]]:
        """Wrap receive to track transcription results."""
        transcripts: list[str] = []
        try:
            for result in self.__wrapped__.receive():
                record_safely(self._record_result, result, transcripts)
                yield result
        except Exception as e:
            self._end_span(e)
            raise

    def _record_result(self, result: Any, transcripts: list[str]) -> None:
        set_response_attributes(self._self_span, result)
        if result.get("type") == "transcript":
            transcripts.append(result.get("text", ""))
        elif result.get("type") == "done" and should_send_prompts():
            content = "".join(transcripts)
            self._self_span.set_attribute("output", build_messages([{"role": "Output", "content": content}]))


def _wrap_websocket(tracer: Tracer, span_name: str, proxy: Callable[[Any, Span], Any]) -> Callable[..., Any]:
    """Wrap a method that opens a websocket."""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        span = tracer.start_span(span_name, kind=SpanKind.CLIENT)
        record_safely(set_request_attributes, span, kwargs)
        token = context_api.attach(set_span_in_context(span))
        try:
            websocket = wrapped(*args, **kwargs)
        except BaseException as e:
            record_failure(span, e)
            span.end()
            raise
        finally:
            context_api.detach(token)
        return proxy(websocket, span)

    return wrapper


def tts_ws_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the method that opens a TTS WebSocket in Cartesia 2.x with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        try:
            websocket = wrapped(*args, **kwargs)
        except BaseException as e:
            span = tracer.start_span(TTS_WEBSOCKET_SPAN_NAME, kind=SpanKind.CLIENT)
            record_failure(span, e)
            span.end()
            raise
        return TtsWebSocketProxy(websocket, tracer)

    return wrapper


def _without_request_span(call: Callable[[], Any]) -> Any:
    token = context_api.attach(context_api.set_value(_IN_SEND_KEY, True))
    try:
        return call()
    finally:
        context_api.detach(token)


async def _awithout_request_span(call: Callable[[], Any]) -> Any:
    token = context_api.attach(context_api.set_value(_IN_SEND_KEY, True))
    try:
        return await call()
    finally:
        context_api.detach(token)


def tts_ws_send_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrap ``send`` of a TTS WebSocket, whose span ends when the audio was read.

    ``send(stream=False)`` returns the whole audio instead of an iterator.
    """

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_stream(
            tracer,
            TTS_WEBSOCKET_SPAN_NAME,
            {},
            partial(_without_request_span, partial(wrapped, *args, **kwargs)),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
            StreamingWrapper,
        )

    return wrapper


def async_tts_ws_send_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async version of :func:`tts_ws_send_wrapper`."""

    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_stream(
            tracer,
            TTS_WEBSOCKET_SPAN_NAME,
            {},
            partial(_awithout_request_span, partial(wrapped, *args, **kwargs)),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
            AsyncStreamingWrapper,
        )

    return wrapper


def _untraced_request(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the event given to a connection if it asks for speech and has no span yet, or None."""
    if should_suppress_instrumentation() or context_api.get_value(_IN_SEND_KEY):
        return None
    try:
        event = to_jsonable(args[0] if args else kwargs.get("event"))
    except Exception:
        logger.debug("Failed to read a Cartesia websocket request", exc_info=True)
        return None
    return event if isinstance(event, dict) and event.get("transcript") else None


def tts_ws_request_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrap ``send`` of the connection that contexts and ``websocket_connect()`` send their requests on.

    The audio is read separately, and may answer several requests. So the span covers the request only.
    """

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        request = _untraced_request(args, kwargs)
        if request is None:
            return wrapped(*args, **kwargs)
        return trace_call(
            tracer,
            TTS_WEBSOCKET_SPAN_NAME,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, request),
            lambda span, response: None,
        )

    return wrapper


def async_tts_ws_request_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async version of :func:`tts_ws_request_wrapper`."""

    async def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        request = _untraced_request(args, kwargs)
        if request is None:
            return await wrapped(*args, **kwargs)
        return await atrace_call(
            tracer,
            TTS_WEBSOCKET_SPAN_NAME,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, request),
            lambda span, response: None,
        )

    return wrapper


def stt_ws_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the STT WebSocket methods with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_websocket(tracer, "cartesia.stt.websocket", SttWebsocketProxy)
