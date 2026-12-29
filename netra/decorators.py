import asyncio
import functools
import inspect
import json
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    Generator,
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

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from netra.netra_logger import NoticeLevel, get_logger

from .config import Config
from .content_capture import is_content_capture_enabled
from .session_manager import SessionManager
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
        span.set_attribute(f"{Config.LIBRARY_NAME}.entity.error", str(exc))
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))
    except Exception:
        logger.debug("Failed to record exception on span", exc_info=True)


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


def _wrap_async_generator_with_span(
    span: trace.Span,
    agen: AsyncGenerator[Any, None],
    span_name: str,
    entity_type: str,
    entity_token: Optional[object] = None,
) -> AsyncGenerator[Any, None]:
    """
    Wrap an async generator so the span remains current for the full iteration and ends afterwards.

    Args:
        span: The OpenTelemetry span to use.
        agen: The async generator to wrap.
        span_name: The name of the span.
        entity_type: The entity type.
        entity_token: Detach token from the matching ``push_entity`` call, passed
            to ``pop_entity`` when the (deferred) iteration completes.

    Returns:
        The wrapped async generator.
    """

    async def _wrapped() -> AsyncGenerator[Any, None]:
        try:
            # Activate span for the entire iteration
            with trace.use_span(span, end_on_exit=False):
                try:
                    async for item in agen:
                        yield item
                except BaseException as e:
                    _record_failure(span, e)
                    raise
                finally:
                    span.end()
                    try:
                        SessionManager.unregister_span(span_name, span)
                    except Exception:
                        logger.exception("Failed to unregister span '%s' from SessionManager", span_name)
        finally:
            # Pop AFTER ``use_span`` exits: its own context detach on exit would
            # otherwise revert the frame removal. The outer finally also runs on
            # GeneratorExit (early break / GC) so the frame is never leaked.
            SessionManager.pop_entity(entity_type, entity_token)

    return _wrapped()


def _wrap_sync_generator_with_span(
    span: trace.Span,
    gen: Generator[Any, None, None],
    span_name: str,
    entity_type: str,
    entity_token: Optional[object] = None,
) -> Generator[Any, None, None]:
    """
    Wrap a sync generator so the span remains current for the full iteration and ends afterwards.

    Args:
        span: The OpenTelemetry span to use.
        gen: The sync generator to wrap.
        span_name: The name of the span.
        entity_type: The entity type.
        entity_token: Detach token from the matching ``push_entity`` call, passed
            to ``pop_entity`` when the (deferred) iteration completes.

    Returns:
        The wrapped sync generator.
    """

    def _wrapped() -> Generator[Any, None, None]:
        try:
            with trace.use_span(span, end_on_exit=False):
                try:
                    for item in gen:
                        yield item
                except BaseException as e:
                    _record_failure(span, e)
                    raise
                finally:
                    span.end()
                    try:
                        SessionManager.unregister_span(span_name, span)
                    except Exception:
                        logger.exception("Failed to unregister span '%s' from SessionManager", span_name)
        finally:
            # Pop AFTER ``use_span`` exits: its own context detach on exit would
            # otherwise revert the frame removal. The outer finally also runs on
            # GeneratorExit (early break / GC) so the frame is never leaked.
            SessionManager.pop_entity(entity_type, entity_token)

    return _wrapped()


def _wrap_streaming_response_with_span(
    span: trace.Span,
    resp: Any,
    span_name: str,
    entity_type: str,
    entity_token: Optional[object] = None,
) -> Any:
    """
    Wrap StreamingResponse.body_iterator with a generator that keeps span current and ends it afterwards.

    Args:
        span: The OpenTelemetry span to use.
        resp: The StreamingResponse to wrap.
        span_name: The name of the span.
        entity_type: The entity type.
        entity_token: Detach token from the matching ``push_entity`` call, passed
            to ``pop_entity`` when the (deferred) stream completes.

    Returns:
        The wrapped StreamingResponse.
    """
    try:
        body_iter = getattr(resp, "body_iterator", None)
        if body_iter is None:
            return resp
        # Async iterator
        if inspect.isasyncgen(body_iter) or hasattr(body_iter, "__aiter__"):

            async def _aiter_wrapper():  # type: ignore[no-untyped-def]
                try:
                    with trace.use_span(span, end_on_exit=False):
                        try:
                            async for chunk in body_iter:
                                yield chunk
                        except BaseException as e:
                            _record_failure(span, e)
                            raise
                        finally:
                            span.end()
                            try:
                                SessionManager.unregister_span(span_name, span)
                            except Exception:
                                logger.exception("Failed to unregister span '%s' from SessionManager", span_name)
                finally:
                    # Pop AFTER ``use_span`` exits (its context detach would
                    # otherwise revert the removal); also runs on GeneratorExit.
                    SessionManager.pop_entity(entity_type, entity_token)

            resp.body_iterator = _aiter_wrapper()  # type: ignore[no-untyped-call]
            return resp

        # Sync iterator
        if inspect.isgenerator(body_iter) or hasattr(body_iter, "__iter__"):

            def _iter_wrapper():  # type: ignore[no-untyped-def]
                try:
                    with trace.use_span(span, end_on_exit=False):
                        try:
                            for chunk in body_iter:
                                yield chunk
                        except BaseException as e:
                            _record_failure(span, e)
                            raise
                        finally:
                            span.end()
                            try:
                                SessionManager.unregister_span(span_name, span)
                            except Exception:
                                logger.exception("Failed to unregister span '%s' from SessionManager", span_name)
                finally:
                    # Pop AFTER ``use_span`` exits (its context detach would
                    # otherwise revert the removal); also runs on GeneratorExit.
                    SessionManager.pop_entity(entity_type, entity_token)

            resp.body_iterator = _iter_wrapper()  # type: ignore[no-untyped-call]
            return resp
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
    span_name = name if name is not None else func.__name__

    if is_async:

        @functools.wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Validate the span type first. ``as_type`` is fixed at decoration
            # time (same result on every call), so failing here avoids pushing an
            # entity or starting a span we would only have to unwind.
            if not isinstance(as_type, SpanType):
                logger.notice("netra: Invalid span type: %s", as_type, level=NoticeLevel.ERROR)
                return

            # Push entity before span starts so processors can capture it
            entity_token = SessionManager.push_entity(entity_type, span_name)

            tracer = trace.get_tracer(module_name)
            span = tracer.start_span(span_name)
            SessionManager.bind_span_to_entity(span, entity_type, entity_token)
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
            if _is_async_generator(result):
                return _wrap_async_generator_with_span(span, result, span_name, entity_type, entity_token)
            if _is_sync_generator(result):
                return _wrap_sync_generator_with_span(span, result, span_name, entity_type, entity_token)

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
            if _is_async_generator(result):
                return _wrap_async_generator_with_span(
                    span, result, span_name, entity_type, entity_token  # type: ignore[arg-type]
                )
            if _is_sync_generator(result):
                return _wrap_sync_generator_with_span(
                    span, result, span_name, entity_type, entity_token  # type: ignore[arg-type]
                )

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
