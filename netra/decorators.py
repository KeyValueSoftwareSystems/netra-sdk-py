import asyncio
import functools
import inspect
import json
import weakref
from contextlib import contextmanager
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
    Dict,
    Generator,
    Iterable,
    Iterator,
    Optional,
    ParamSpec,
    Tuple,
    TypeVar,
    Union,
    cast,
)

try:
    # Optional import: only present in FastAPI/Starlette environments
    from starlette.responses import StreamingResponse
except Exception:  # pragma: no cover - starlette may not be installed in some environments
    StreamingResponse = None

from opentelemetry import baggage
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from netra.netra_logger import NoticeLevel, get_logger

from .config import Config
from .content_capture import is_content_capture_enabled
from .session_manager import ENTITY_CONTEXT_KEYS, SessionManager
from .span_wrapper import SpanType

logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

F_Callable = TypeVar("F_Callable", bound=Callable[..., Any])
C = TypeVar("C", bound=type)


_MAX_SERIALIZED_LENGTH = 1000


def _bounded_default(value: Any) -> Optional[str]:
    """
    JSON ``default`` hook that avoids stringifying huge binary payloads in full.

    ``str(bytes)`` of a 30 MB payload builds a ~120 MB string only to be cut to
    ``_MAX_SERIALIZED_LENGTH`` characters. Slicing first yields the same leading
    characters at a fraction of the cost.

    Args:
        value: The non-JSON-native value to convert.

    Returns:
        The string form of the value, or ``None`` if a bytes-like value isn't
        valid UTF-8 (matching OTel's own attribute-cleaning behavior).
    """
    if isinstance(value, (bytes, bytearray, memoryview)):
        # Slice the raw bytes to the limit *before* decoding -- decoding (like
        # ``str()``) is an O(payload size) pass, and this is the only place
        # that guards against it running over a huge buffer.
        raw = value[:_MAX_SERIALIZED_LENGTH]
        if isinstance(raw, memoryview):
            raw = raw.tobytes()  # bytes/bytearray decode() directly; memoryview has no decode()
        try:
            decoded = raw.decode()
        except UnicodeDecodeError:
            logger.warning("Byte attribute could not be decoded.")
            return None
    else:
        decoded = str(value)

    return decoded[:_MAX_SERIALIZED_LENGTH]


def _json_dumps_truncated(value: Any, limit: int = _MAX_SERIALIZED_LENGTH) -> str:
    """
    Serialize a value to JSON, stopping as soon as ``limit`` characters are produced.

    Produces the same result as ``json.dumps(value, default=str)[:limit]`` without
    encoding the remainder of large structures.

    Args:
        value: The value to serialize.
        limit: The maximum number of characters to return.

    Returns:
        The (possibly truncated) JSON string.
    """
    chunks = []
    length = 0
    for chunk in json.JSONEncoder(default=_bounded_default).iterencode(value):
        chunks.append(chunk)
        length += len(chunk)
        if length >= limit:
            break
    return "".join(chunks)[:limit]


def _serialize_value(value: Any) -> str:
    """
    Safely serialize a value to string for span attributes.

    Args:
        value: The value to serialize.

    Returns:
        The serialized value as a string.
    """
    try:
        if isinstance(value, (str, int, float, bool, type(None))):
            return str(value)
        elif isinstance(value, (list, dict, tuple)):
            return _json_dumps_truncated(value)
        else:
            bounded = _bounded_default(value)
            return bounded[:_MAX_SERIALIZED_LENGTH] if bounded is not None else ""
    except Exception:
        return str(type(value).__name__)


def _add_span_attributes(
    span: trace.Span, func: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], entity_type: str
) -> None:
    """
    Helper function to add span attributes from function parameters.

    Args:
        span: The OpenTelemetry span to add attributes to.
        func: The function to get parameters from.
        args: The arguments to the function.
        kwargs: The keyword arguments to the function.
        entity_type: The entity type.
    """
    if not span.is_recording():
        return

    span.set_attribute(f"{Config.LIBRARY_NAME}.entity.type", entity_type)

    # Arguments are the caller's content: skip serializing them at all when
    # trace_content is off, rather than relying on the export-time strip.
    if not is_content_capture_enabled():
        return

    try:
        sig = inspect.signature(func)
        param_names = list(sig.parameters.keys())
        input_data = {}

        for i, arg in enumerate(args):
            if i < len(param_names):
                param_name = param_names[i]
                if param_name not in ("self", "cls"):
                    input_data[param_name] = _serialize_value(arg)

        for key, value in kwargs.items():
            input_data[key] = _serialize_value(value)

        if input_data:
            span.set_attribute("input", json.dumps(input_data))

    except Exception as e:
        span.set_attribute("input_error", str(e))


def _span_has_output(span: trace.Span) -> bool:
    """Return True if the span already has a non-empty ``output`` attribute set.

    Checks both the public ``attributes`` property and the internal
    ``_attributes`` dict for compatibility with different span implementations.
    Returns False on any error to ensure output is never silently dropped.

    Args:
        span: The span to inspect.

    Returns:
        True if a non-empty ``output`` attribute is already present on the span.
    """
    try:
        for attr_name in ("attributes", "_attributes"):
            attrs = getattr(span, attr_name, None)
            if attrs is not None and "output" in attrs and attrs["output"]:
                return True
    except Exception:
        logger.debug("_span_has_output: error inspecting span attributes", exc_info=True)
    return False


def _add_output_attributes(span: trace.Span, result: Any) -> None:
    """
    Helper function to add output attributes to span.

    Skips setting ``output`` if the user already set it manually via
    ``Netra.set_output()`` inside the decorated function — the explicit
    value takes priority over the auto-captured return value.

    Args:
        span: The OpenTelemetry span to add attributes to.
        result: The result to serialize and add as an attribute.
    """
    try:
        if not span.is_recording() or not is_content_capture_enabled() or _span_has_output(span):
            return
        serialized_output = _serialize_value(result)
        span.set_attribute("output", serialized_output)
    except Exception as e:
        span.set_attribute("output_error", str(e))


def _record_failure(span: trace.Span, exc: BaseException) -> None:
    """
    Record an exception that escaped the decorated callable, before the span ends.

    ``asyncio.CancelledError`` and ``GeneratorExit`` are normal control flow
    (a client disconnect, a timeout, a consumer stopping early), so they mark
    the span as cancelled instead of failing it. ``SystemExit`` with a success
    code is not an error either. Everything else, including ``KeyboardInterrupt``
    and a non-zero ``SystemExit``, sets ERROR status.

    Args:
        span: The span to annotate. Must not have ended yet.
        exc: The exception propagating out of the decorated callable.
    """
    try:
        if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
            span.set_attribute(f"{Config.LIBRARY_NAME}.entity.cancelled", True)
            return
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            return
        message = _exception_message(exc)
        span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {message}"))
        span.set_attribute(f"{Config.LIBRARY_NAME}.entity.error", message)
        _add_exception_event(span, exc, message)
    except Exception:
        logger.debug("Failed to record exception on span", exc_info=True)


def _exception_message(exc: BaseException) -> str:
    """Return ``str(exc)``, or a placeholder when the exception's own ``__str__`` raises."""
    try:
        return str(exc)
    except Exception:
        return "<exception str() failed>"


def _add_exception_event(span: trace.Span, exc: BaseException, message: str) -> None:
    """
    Add the standard ``exception`` event, also for an exception that can't be converted to text.

    Args:
        span: The span to annotate.
        exc: The exception to record.
        message: The text to record when ``record_exception`` fails on ``str(exc)``.
    """
    try:
        span.record_exception(exc)
    except Exception:
        span.add_event("exception", {"exception.type": type(exc).__qualname__, "exception.message": message})


def _finalize_span(span: trace.Span, span_name: str, entity_type: str, entity_token: Optional[object]) -> None:
    """
    End the span and release the SessionManager state bound to it.

    Must run after ``trace.use_span`` has exited: its context detach on exit
    would otherwise revert the ``pop_entity`` frame removal.

    Args:
        span: The span to end.
        span_name: The name the span was registered under.
        entity_type: The entity type pushed for this span.
        entity_token: Detach token from the matching ``push_entity`` call.
    """
    span.end()
    _release_session_state(span, span_name, entity_type, entity_token)


def _release_session_state(span: trace.Span, span_name: str, entity_type: str, entity_token: Optional[object]) -> None:
    """
    Remove the span and its entity frame from the caller's SessionManager state.

    Args:
        span: The registered span.
        span_name: The name the span was registered under.
        entity_type: The entity type pushed for this span.
        entity_token: Detach token from the matching ``push_entity`` call.
    """
    try:
        SessionManager.unregister_span(span_name, span)
    except Exception:
        logger.exception("Failed to unregister span '%s' from SessionManager", span_name)
    SessionManager.pop_entity(entity_type, entity_token)


def _is_streaming_response(obj: Any) -> bool:
    """
    Return True if obj is a Starlette StreamingResponse instance.

    Args:
        obj: The object to check.

    Returns:
        True if obj is a StreamingResponse instance, False otherwise.
    """
    if StreamingResponse is None:
        return False
    try:
        return isinstance(obj, StreamingResponse)
    except Exception:
        return False


def _is_async_generator(obj: Any) -> bool:
    """
    Return True if obj is an async generator.

    Args:
        obj: The object to check.

    Returns:
        True if obj is an async generator, False otherwise.
    """
    return inspect.isasyncgen(obj)


def _is_sync_generator(obj: Any) -> bool:
    """
    Return True if obj is a sync generator.

    Args:
        obj: The object to check.

    Returns:
        True if obj is a sync generator, False otherwise.
    """
    return inspect.isgenerator(obj)


class _IterationContext:
    """
    The tracing state of a decorated generator or stream body.

    It is current only while the body runs, and the reader gets its own state back at every
    ``yield``. So what the body sets or opens (a session id, a span) lasts from one item to
    the next without reaching the reader, and a reader that stops early is left with nothing
    to clean up. That matters for async generators: an abandoned one is closed from another
    task, which can't undo changes made in the reader's.

    What the reader puts in the OpenTelemetry context also flows in: session, user and tenant
    ids, custom attributes, the prompt of ``use_prompt``, the flag of
    ``suppress_instrumentation``. Applications often set these after creating the generator,
    around the loop that reads it. The rule for each value is that **the last change wins**:
    one the reader changed since the previous item replaces the body's, and otherwise the
    body keeps its own. A value that is merely missing when the first item is read doesn't
    count as a change, because a streaming response is often read in a task that never had
    it. The reader's current span and entity names never flow in: the body has its own.

    Known limit: when each item is read in a different ``contextvars`` context (Starlette does
    that for a sync generator), OpenTelemetry can't undo a span that the body holds open
    across a ``yield``, so the next span in the body becomes a child of that ended span.
    """

    def __init__(self, context: otel_context.Context) -> None:
        """
        Capture the state the body starts from.

        Args:
            context: The OpenTelemetry context for the first item. Its current span is the
                parent of what the body traces.
        """
        self.is_started = False
        self._context = context
        self._registry = SessionManager.get_span_registry()
        self._reader_context = otel_context.get_current()

    @contextmanager
    def active(self) -> Iterator[None]:
        """Make the state current, and keep what the body changed in it for the next item."""
        reader_registry = SessionManager.get_span_registry()
        self._apply_reader_changes()
        self.is_started = True
        token = otel_context.attach(self._context)
        SessionManager.set_span_registry(self._registry)
        try:
            yield
        finally:
            self._context = otel_context.get_current()
            self._registry = SessionManager.get_span_registry()
            otel_context.detach(token)
            SessionManager.set_span_registry(reader_registry)

    def _apply_reader_changes(self) -> None:
        """Copy what the reader changed since the previous item into the body's context."""
        previous, current = self._reader_context, otel_context.get_current()
        if current is previous:
            return
        self._reader_context = current

        values: Dict[str, object] = dict(self._context)
        for name in current.keys() - ENTITY_CONTEXT_KEYS:
            if name not in previous or previous[name] is not current[name]:
                values[name] = current[name]
        if self.is_started:
            for name in previous.keys() - current.keys() - ENTITY_CONTEXT_KEYS:
                values.pop(name, None)
        # The current span is one of the values too, and the body keeps its own.
        context = trace.set_span_in_context(trace.get_current_span(self._context), otel_context.Context(values))

        # Baggage is another. It holds many ids, and the rule applies to each of them.
        previous_ids, current_ids = baggage.get_all(previous), baggage.get_all(current)
        ids = dict(baggage.get_all(self._context))
        ids.update({name: value for name, value in current_ids.items() if previous_ids.get(name) != value})
        if self.is_started:
            for name in previous_ids.keys() - current_ids.keys():
                ids.pop(name, None)
        context = baggage.clear(context)
        for name, value in ids.items():
            context = baggage.set_baggage(name, value, context)
        self._context = context


def _trace_iteration(
    span: trace.Span, iterable: Any, span_name: str, entity_type: str, entity_token: Optional[object]
) -> Any:
    """
    Wrap a generator or stream body returned by a decorated function, whose span has already started.

    Args:
        span: The span of the decorated function. Ends when the iteration does.
        iterable: The sync or async iterable to wrap.
        span_name: The name the span was registered under.
        entity_type: The entity type pushed for the span.
        entity_token: Token from the matching ``push_entity`` call.

    Returns:
        A generator of the same kind as ``iterable``.
    """
    context = _IterationContext(trace.set_span_in_context(span))
    _release_session_state(span, span_name, entity_type, entity_token)

    iterate = _aiterate_with_span if hasattr(iterable, "__aiter__") else _iterate_with_span
    traced = iterate(iterable, context, lambda: span)
    # Python runs none of a generator that is never iterated, not even its ``finally``.
    weakref.finalize(traced, _end_unread_span, span, context)
    return traced


def _end_unread_span(span: trace.Span, context: _IterationContext) -> None:
    """
    End the span of a generator that was discarded before its first item.

    Args:
        span: The span to end.
        context: The state of the iteration, which ends the span itself once started.
    """
    if context.is_started:
        return
    _record_failure(span, GeneratorExit())
    span.end()


def _iterate_with_span(
    iterable: Iterable[Any], context: _IterationContext, get_span: Callable[[], trace.Span]
) -> Generator[Any, Any, Any]:
    """
    Behave like ``iterable`` and end its span when the iteration ends, however it ends.

    Equivalent to ``return (yield from iterable)`` with the body running in ``context``:
    values and exceptions sent in reach the body, and stopping early closes it. The body is
    closed before the span ends, so that spans it holds open end first, inside ``context``.

    Args:
        iterable: The generator or stream body to iterate.
        context: The state to run the body in.
        get_span: Returns the span covering the iteration, starting it if needed. Called once,
            in ``context``, when the first item is requested.
    """
    with context.active():
        span = get_span()
    del get_span  # it holds the call's arguments
    try:
        with context.active():
            iterator = iter(iterable)
        next_item: Callable[[], Any] = functools.partial(next, iterator)
        resume = next_item
        while True:
            with context.active():
                try:
                    item = resume()
                except StopIteration as stop:
                    return stop.value
                finally:
                    resume = next_item
            try:
                sent = yield item
            except GeneratorExit:
                if hasattr(iterator, "close"):
                    with context.active():
                        iterator.close()
                raise
            except BaseException as e:
                if not hasattr(iterator, "throw"):
                    raise
                resume = functools.partial(iterator.throw, e)
            else:
                if sent is not None:
                    resume = functools.partial(cast(Generator[Any, Any, Any], iterator).send, sent)
    except BaseException as e:
        _record_failure(span, e)
        raise
    finally:
        span.end()


async def _aiterate_with_span(
    iterable: AsyncIterable[Any], context: _IterationContext, get_span: Callable[[], trace.Span]
) -> AsyncGenerator[Any, Any]:
    """
    Async version of :func:`_iterate_with_span`.

    Args:
        iterable: The async generator or stream body to iterate.
        context: The state to run the body in.
        get_span: Returns the span covering the iteration, starting it if needed. Called once,
            in ``context``, when the first item is requested.
    """
    with context.active():
        span = get_span()
    del get_span  # it holds the call's arguments
    try:
        with context.active():
            iterator = aiter(iterable)
        next_item: Callable[[], Awaitable[Any]] = functools.partial(anext, iterator)
        resume = next_item
        while True:
            with context.active():
                try:
                    item = await resume()
                except StopAsyncIteration:
                    return
                finally:
                    resume = next_item
            try:
                sent = yield item
            except GeneratorExit:
                # ``ag_running``: at loop shutdown asyncio closes every generator at once, and
                # may already be closing this one.
                if hasattr(iterator, "aclose") and not getattr(iterator, "ag_running", False):
                    with context.active():
                        await iterator.aclose()
                raise
            except BaseException as e:
                if not hasattr(iterator, "athrow"):
                    raise
                resume = functools.partial(iterator.athrow, e)
            else:
                if sent is not None:
                    resume = functools.partial(cast(AsyncGenerator[Any, Any], iterator).asend, sent)
    except BaseException as e:
        _record_failure(span, e)
        raise
    finally:
        span.end()


def _wrap_streaming_response_with_span(
    span: trace.Span,
    resp: Any,
    span_name: str,
    entity_type: str,
    entity_token: Optional[object] = None,
) -> Any:
    """
    Wrap StreamingResponse.body_iterator so the span covers the streaming of the body.

    Args:
        span: The OpenTelemetry span to use.
        resp: The StreamingResponse to wrap.
        span_name: The name of the span.
        entity_type: The entity type.
        entity_token: Token from the matching ``push_entity`` call.

    Returns:
        The wrapped StreamingResponse.
    """
    try:
        body_iter = getattr(resp, "body_iterator", None)
        if body_iter is None:
            return resp
        if hasattr(body_iter, "__aiter__") or hasattr(body_iter, "__iter__"):
            resp.body_iterator = _trace_iteration(span, body_iter, span_name, entity_type, entity_token)
    except Exception:
        logger.exception("Failed to wrap StreamingResponse with span '%s'", span_name)
    return resp


def _create_function_wrapper(
    func: Callable[P, R],
    entity_type: str,
    name: Optional[str] = None,
    as_type: Optional[SpanType] = SpanType.SPAN,
) -> Callable[P, R]:
    """
    Create a function wrapper that creates a span and adds attributes to it.

    Args:
        func: The function to wrap.
        entity_type: The entity type.
        name: Optional custom name for the span.
        as_type: The type of span (SPAN, AGENT, TOOL, etc.).

    Returns:
        The wrapped function.
    """
    module_name = func.__name__
    is_async = inspect.iscoroutinefunction(func)
    is_generator_function = inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func)
    span_name = name if name is not None else func.__name__

    def start_entity_span() -> Tuple[trace.Span, Optional[object]]:
        """Start and register the span of one call. Returns it with its ``pop_entity`` token."""
        # Push entity before span starts so processors can capture it
        entity_token = SessionManager.push_entity(entity_type, span_name)

        tracer = trace.get_tracer(module_name)
        span = tracer.start_span(span_name)
        SessionManager.bind_span_to_entity(span, entity_type, entity_token)
        # Set span type if provided
        if as_type is not None:
            try:
                span.set_attribute("netra.span.type", as_type.value)
            except Exception:
                pass
        # Register and activate span
        try:
            SessionManager.register_span(span_name, span)
            SessionManager.set_current_span(span)
        except Exception:
            logger.exception("Failed to register span '%s' with SessionManager", span_name)
        return span, entity_token

    def call_generator_function(*args: Any, **kwargs: Any) -> Any:
        """
        Call a decorated generator function, starting its span when the first item is requested.

        A generator that is never iterated runs none of its body, so it gets no span. The
        span's parent is the span that is active now, not where the generator is read.
        """
        context = _IterationContext(otel_context.get_current())
        try:
            generator = func(*args, **kwargs)
        except BaseException as e:  # wrong arguments; the body has not run
            span, entity_token = start_entity_span()
            _record_failure(span, e)
            _finalize_span(span, span_name, entity_type, entity_token)
            raise

        def start_span() -> trace.Span:
            span, _ = start_entity_span()
            otel_context.attach(trace.set_span_in_context(span))
            _add_span_attributes(span, func, args, kwargs, entity_type)
            return span

        iterate = _aiterate_with_span if _is_async_generator(generator) else _iterate_with_span
        return iterate(cast(Any, generator), context, start_span)

    if is_async:

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Validate the span type first. ``as_type`` is fixed at decoration
            # time (same result on every call), so failing here avoids pushing an
            # entity or starting a span we would only have to unwind.
            if not isinstance(as_type, SpanType):
                logger.notice("netra: Invalid span type: %s", as_type, level=NoticeLevel.ERROR)
                return

            span, entity_token = start_entity_span()

            # BaseException, not Exception: cancellation, Ctrl-C and sys.exit must
            # still end the span, or the whole trace is never exported. The
            # handler runs after ``use_span`` has exited, so ``pop_entity`` is not
            # reverted by its context detach.
            try:
                with trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
                    _add_span_attributes(span, func, args, kwargs, entity_type)
                    result = await cast(Awaitable[Any], func(*args, **kwargs))
            except BaseException as e:
                _record_failure(span, e)
                _finalize_span(span, span_name, entity_type, entity_token)
                raise

            # If result is streaming, defer span end to when stream completes
            if _is_streaming_response(result):
                return _wrap_streaming_response_with_span(span, result, span_name, entity_type, entity_token)
            if _is_async_generator(result) or _is_sync_generator(result):
                return _trace_iteration(span, result, span_name, entity_type, entity_token)

            # Non-streaming: finalize now
            _add_output_attributes(span, result)
            _finalize_span(span, span_name, entity_type, entity_token)
            return result

        return cast(Callable[P, R], async_wrapper)

    else:

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Validate the span type first. ``as_type`` is fixed at decoration
            # time (same result on every call), so failing here avoids pushing an
            # entity or starting a span we would only have to unwind. ``None`` is
            # allowed (the span simply carries no type attribute).
            if as_type is not None and not isinstance(as_type, SpanType):
                logger.notice("netra: Invalid span type: %s", as_type, level=NoticeLevel.ERROR)
                return

            if is_generator_function:
                return call_generator_function(*args, **kwargs)

            span, entity_token = start_entity_span()

            # See the async wrapper: BaseException, and handled after ``use_span`` exits.
            try:
                with trace.use_span(span, end_on_exit=False, record_exception=False, set_status_on_exception=False):
                    _add_span_attributes(span, func, args, kwargs, entity_type)
                    result = func(*args, **kwargs)
            except BaseException as e:
                _record_failure(span, e)
                _finalize_span(span, span_name, entity_type, entity_token)
                raise

            # If result is streaming, defer span end to when stream completes
            if _is_streaming_response(result):
                return _wrap_streaming_response_with_span(span, result, span_name, entity_type, entity_token)
            if _is_async_generator(result) or _is_sync_generator(result):
                return _trace_iteration(span, result, span_name, entity_type, entity_token)

            # Non-streaming: finalize now
            _add_output_attributes(span, result)
            _finalize_span(span, span_name, entity_type, entity_token)
            return result

        return cast(Callable[P, R], sync_wrapper)


def _is_internal_method(method_name: str) -> bool:
    """Check whether a method name is internal (private or dunder).

    A method is considered internal if its name starts with an underscore,
    which covers single-underscore private (``_helper``), name-mangled
    (``__private``), and dunder/magic (``__init__``) methods.

    Args:
        method_name: The name of the method to check.

    Returns:
        True if the method is internal, False otherwise.
    """
    return method_name.startswith("_")


def _wrap_class_methods(
    cls: C,
    entity_type: str,
    name: Optional[str] = None,
    as_type: Optional[SpanType] = SpanType.SPAN,
    capture_internal_methods: bool = False,
) -> C:
    """
    Wrap all callable methods of a class with a span.

    Args:
        cls: The class to wrap.
        entity_type: The entity type.
        name: Optional custom name for the span.
        as_type: The type of span (SPAN, AGENT, TOOL, etc.).
        capture_internal_methods: If True, private and dunder methods (those
            starting with ``_``) are also wrapped. Defaults to False.

    Returns:
        The wrapped class.
    """
    class_name = name if name is not None else cls.__name__
    for attr_name in list(cls.__dict__):
        if not capture_internal_methods and _is_internal_method(attr_name):
            continue

        raw = cls.__dict__[attr_name]
        method_span_name = f"{class_name}.{attr_name}"

        if isinstance(raw, staticmethod):
            func = raw.__func__
            wrapped = _create_function_wrapper(func, entity_type, method_span_name, as_type=as_type)
            setattr(cls, attr_name, staticmethod(wrapped))
        elif isinstance(raw, classmethod):
            func = raw.__func__
            wrapped = _create_function_wrapper(func, entity_type, method_span_name, as_type=as_type)
            setattr(cls, attr_name, classmethod(wrapped))
        elif callable(raw) and inspect.isfunction(raw):
            wrapped = _create_function_wrapper(raw, entity_type, method_span_name, as_type=as_type)
            setattr(cls, attr_name, wrapped)
    return cls


def workflow(
    target: Union[Callable[P, R], C, None] = None,
    *,
    name: Optional[str] = None,
    capture_internal_methods: bool = False,
) -> Union[Callable[P, R], C, Callable[[Callable[P, R]], Callable[P, R]]]:
    """
    Workflow decorator to wrap a function or class with a span.

    Args:
        target: The function or class to wrap.
        name: Optional custom name for the span.
        capture_internal_methods: If True, private and dunder methods (those
            starting with ``_``) within a decorated class are also captured.
            Defaults to False. Has no effect when decorating a function.

    Returns:
        The wrapped function or class.
    """

    def decorator(obj: Union[Callable[P, R], C]) -> Union[Callable[P, R], C]:
        if inspect.isclass(obj):
            return _wrap_class_methods(
                cast(C, obj), "workflow", name, capture_internal_methods=capture_internal_methods
            )
        else:
            return _create_function_wrapper(cast(Callable[P, R], obj), "workflow", name)

    if target is not None:
        return decorator(target)
    return decorator


def agent(
    target: Union[Callable[P, R], C, None] = None,
    *,
    name: Optional[str] = None,
    capture_internal_methods: bool = False,
) -> Union[Callable[P, R], C, Callable[[Callable[P, R]], Callable[P, R]]]:
    """
    Agent decorator to wrap a function or class with a span.

    Args:
        target: The function or class to wrap.
        name: Optional custom name for the span.
        capture_internal_methods: If True, private and dunder methods (those
            starting with ``_``) within a decorated class are also captured.
            Defaults to False. Has no effect when decorating a function.

    Returns:
        The wrapped function or class.
    """

    def decorator(obj: Union[Callable[P, R], C]) -> Union[Callable[P, R], C]:
        if inspect.isclass(obj):
            return _wrap_class_methods(
                cast(C, obj),
                "agent",
                name,
                as_type=SpanType.AGENT,
                capture_internal_methods=capture_internal_methods,
            )
        else:
            return _create_function_wrapper(cast(Callable[P, R], obj), "agent", name, as_type=SpanType.AGENT)

    if target is not None:
        return decorator(target)
    return decorator


def task(
    target: Union[Callable[P, R], C, None] = None,
    *,
    name: Optional[str] = None,
    capture_internal_methods: bool = False,
) -> Union[Callable[P, R], C, Callable[[Callable[P, R]], Callable[P, R]]]:
    """
    Task decorator to wrap a function or class with a span.

    Args:
        target: The function or class to wrap.
        name: Optional custom name for the span.
        capture_internal_methods: If True, private and dunder methods (those
            starting with ``_``) within a decorated class are also captured.
            Defaults to False. Has no effect when decorating a function.

    Returns:
        The wrapped function or class.
    """

    def decorator(obj: Union[Callable[P, R], C]) -> Union[Callable[P, R], C]:
        if inspect.isclass(obj):
            return _wrap_class_methods(
                cast(C, obj),
                "task",
                name,
                as_type=SpanType.TOOL,
                capture_internal_methods=capture_internal_methods,
            )
        else:
            return _create_function_wrapper(cast(Callable[P, R], obj), "task", name, as_type=SpanType.TOOL)

    if target is not None:
        return decorator(target)
    return decorator


def span(
    target: Union[Callable[P, R], C, None] = None,
    *,
    name: Optional[str] = None,
    as_type: Optional[SpanType] = SpanType.SPAN,
    capture_internal_methods: bool = False,
) -> Union[Callable[P, R], C, Callable[[Callable[P, R]], Callable[P, R]]]:
    """
    Span decorator to wrap a function or class with a span.

    Args:
        target: The function or class to wrap.
        name: Optional custom name for the span.
        as_type: The type of span (SPAN, AGENT, TOOL, etc.).
        capture_internal_methods: If True, private and dunder methods (those
            starting with ``_``) within a decorated class are also captured.
            Defaults to False. Has no effect when decorating a function.

    Returns:
        The wrapped function or class.
    """

    def decorator(obj: Union[Callable[P, R], C]) -> Union[Callable[P, R], C]:
        if inspect.isclass(obj):
            return _wrap_class_methods(
                cast(C, obj),
                "span",
                name,
                as_type=as_type,
                capture_internal_methods=capture_internal_methods,
            )
        else:
            return _create_function_wrapper(cast(Callable[P, R], obj), "span", name, as_type=as_type)

    if target is not None:
        return decorator(target)
    return decorator
