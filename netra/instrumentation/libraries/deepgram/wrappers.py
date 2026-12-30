from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple

from opentelemetry.trace import Span, SpanKind, Tracer
from opentelemetry.trace.status import Status, StatusCode
from wrapt import ObjectProxy

from netra.instrumentation.libraries.deepgram.utils import (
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
    record_failure,
    record_safely,
    trace_stream,
)
from netra.instrumentation.span_utils import record_span_timing

TRANSCRIBE_URL_SPAN_NAME = "deepgram.transcribe_url"
TRANSCRIBE_FILE_SPAN_NAME = "deepgram.transcribe_file"
ANALYZE_SPAN_NAME = "deepgram.analyze"
GENERATE_SPAN_NAME = "deepgram.generate"
LISTEN_V1_CONNECT_SPAN_NAME = "deepgram.listen.v1.connect"
LISTEN_V2_CONNECT_SPAN_NAME = "deepgram.listen.v2.connect"
SPEAK_V1_CONNECT_SPAN_NAME = "deepgram.speak.v1.connect"
AGENT_V1_CONNECT_SPAN_NAME = "deepgram.agent.v1.connect"


RESPONSE_DURATION = "deepgram.response.duration"
WEBSOCKET_DURATION = "deepgram.websocket.duration"


class _ConnectionSpan:
    """The span of one websocket connection. It ends once: whichever of its ends comes first counts."""

    def __init__(self, span: Span) -> None:
        self.span = span
        # Emptied by whoever ends the span: ``pop`` is atomic, so two threads can't both end it.
        self._open_span = [span]

    def end(self, error: Any = None, is_abandoned: bool = False) -> None:
        """End the span.

        Args:
            error: The exception that ended the connection, if any.
            is_abandoned: Whether the application dropped the connection without closing it.
        """
        try:
            span = self._open_span.pop()
        except IndexError:
            return
        try:
            record_safely(record_span_timing, span, WEBSOCKET_DURATION)
            if error is not None:
                record_failure(span, error)
            elif is_abandoned:
                span.set_attribute(CANCELLED_ATTRIBUTE, True)
            else:
                span.set_status(Status(StatusCode.OK))
        finally:
            span.end()


class WebSocketConnectionProxy(ObjectProxy):  # type: ignore[misc]
    """Proxy of a connection that records its messages, and ends the span when it closes or fails."""

    def __init__(self, connection: Any, connection_span: _ConnectionSpan) -> None:
        super().__init__(connection)
        self._self_connection_span = connection_span

    def on(self, event_type: Any, handler: Callable[..., Any]) -> Any:
        """
        Connection event handler.

        Args:
            event_type: The event type.
            handler: The event handler.
        """
        event_name = getattr(event_type, "name", str(event_type))

        if event_name == "MESSAGE":

            def wrapped_message_handler(*args: Any, **kwargs: Any) -> Any:
                message = args[0] if args else kwargs.get("message")
                record_safely(set_response_attributes, self._self_connection_span.span, message)
                return handler(*args, **kwargs)

            return self.__wrapped__.on(event_type, wrapped_message_handler)

        if event_name in ("CLOSE", "ERROR"):

            def wrapped_close_error_handler(*args: Any, **kwargs: Any) -> Any:
                error = args[0] if (event_name == "ERROR" and args) else None
                self._self_connection_span.end(error)
                return handler(*args, **kwargs)

            return self.__wrapped__.on(event_type, wrapped_close_error_handler)

        return self.__wrapped__.on(event_type, handler)


class _ConnectProxy:
    """What the sync and async proxies of ``connect()`` share."""

    def __init__(self, context_manager: Any, span: Span) -> None:
        """
        Wrap a context manager.

        Args:
            context_manager: The context manager to wrap.
            span: The span of the connection.
        """
        self._context_manager = context_manager
        self._connection_span = _ConnectionSpan(span)

    def __del__(self) -> None:
        """End the span of a connection that was never entered or never left."""
        try:
            self._connection_span.end(is_abandoned=True)
        except Exception:
            pass


class ContextManagerProxy(_ConnectProxy):
    """Context manager proxy for sync websocket connections."""

    def __enter__(self) -> WebSocketConnectionProxy:
        try:
            connection = self._context_manager.__enter__()
        except BaseException as e:
            self._connection_span.end(e)
            raise
        return WebSocketConnectionProxy(connection, self._connection_span)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            result = self._context_manager.__exit__(exc_type, exc_val, exc_tb)
        except BaseException as e:
            self._connection_span.end(e)
            raise
        self._connection_span.end(exc_val)
        return result


class AsyncContextManagerProxy(_ConnectProxy):
    """Async context manager proxy for async websocket connections."""

    async def __aenter__(self) -> WebSocketConnectionProxy:
        try:
            connection = await self._context_manager.__aenter__()
        except BaseException as e:
            self._connection_span.end(e)
            raise
        return WebSocketConnectionProxy(connection, self._connection_span)

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            result = await self._context_manager.__aexit__(exc_type, exc_val, exc_tb)
        except BaseException as e:
            self._connection_span.end(e)
            raise
        self._connection_span.end(exc_val)
        return result


class _DeepgramStream(BaseLLMStream):
    """What the wrappers of generated audio share. The chunks are bytes, with nothing to record."""

    _duration_attribute = RESPONSE_DURATION
    _chunk_event = None

    def _apply_response_attributes(self) -> None:
        self._self_span.set_attribute("netra.span.type", "GENERATION")


class StreamingWrapper(_DeepgramStream, LLMStream):
    """Wrapper for a sync audio stream."""


class AsyncStreamingWrapper(_DeepgramStream, AsyncLLMStream):
    """Wrapper for an async audio stream."""


def _record_response(span: Span, response: Any) -> None:
    record_span_timing(span, RESPONSE_DURATION)
    set_response_attributes(span, response)


def wrap_sync(
    tracer: Tracer,
    span_name: str,
    source_type: str | None = None,
) -> Callable[..., Any]:
    """
    Wrap a sync method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
        span_name: The name of the span to create.
        source_type: Optional type of the source (e.g. "url" or "file").
    """
    return _wrap_method(tracer, span_name, StreamingWrapper, source_type)


def _wrap_method(
    tracer: Tracer, span_name: str, wrap: Callable[[Span, Any], Any], source_type: Optional[str] = None
) -> Callable[..., Any]:
    """Return a wrapper for a method that is called without ``await``, whether or not it returns a stream."""

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_stream(
            tracer,
            span_name,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs, source_type),
            _record_response,
            wrap,
        )

    return wrapper


def wrap_async(
    tracer: Tracer,
    span_name: str,
    source_type: str | None = None,
) -> Callable[..., Any]:
    """
    Wrap an async method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
        span_name: The name of the span to create.
        source_type: Optional type of the source (e.g. "url" or "file").
    """

    async def async_wrapper(
        wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_call(
            tracer,
            span_name,
            {},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs, source_type),
            _record_response,
        )

    return async_wrapper


def wrap_connect(tracer: Tracer, span_name: str) -> Callable[..., Any]:
    """
    Wrap the connect method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
        span_name: The name of the span to create.
    """
    return _wrap_connect(tracer, span_name, ContextManagerProxy)


def wrap_connect_async(tracer: Tracer, span_name: str) -> Callable[..., Any]:
    """
    Wrap async connect methods that return async context managers.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
        span_name: The name of the span to create.
    """
    return _wrap_connect(tracer, span_name, AsyncContextManagerProxy)


def _wrap_connect(tracer: Tracer, span_name: str, proxy: Callable[[Any, Span], Any]) -> Callable[..., Any]:
    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        span = tracer.start_span(span_name, kind=SpanKind.CLIENT)
        record_safely(set_request_attributes, span, kwargs)
        try:
            context_manager = wrapped(*args, **kwargs)
        except BaseException as e:
            record_failure(span, e)
            span.end()
            raise
        return proxy(context_manager, span)

    return wrapper


def wrap_async_generator(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the async generate method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_method(tracer, GENERATE_SPAN_NAME, AsyncStreamingWrapper)
