"""Keeps the tokens of an Anthropic call on the span that has its messages.

``anthropic`` 1.14.0 and newer makes its own span for each call. It ends before the one of the instrumentation
(from traceloop), and may be exported at once. So when it ends, it has to be certain that the other span will
still be exported with the tokens. It is while the instrumentation's own code runs, which ends its span before it
returns: during ``create``, and during each step of a stream that is read through its wrapper.

:func:`install` puts those pieces of code in an :func:`instrumented_call`. ``InstrumentationSpanProcessor`` reports
the spans that start and end there. Any other call keeps its tokens on the span of the library.
"""

import sys
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Mapping, Optional

from wrapt import wrap_function_wrapper

from netra.instrumentation.reply_usage import is_blocked_by_name
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_INSTRUMENTATION_MODULE = "opentelemetry.instrumentation.anthropic"
_LIBRARY_TRACING_MODULE = "anthropic._tracing"

# On the span of the instrumentation: the id of the library's span for the same call. The two can end in different
# pieces of code
_LIBRARY_SPAN_ID_FIELD = "_netra_anthropic_library_span_id"


class InstrumentedCall:
    """A piece of the instrumentation's code that is running, and the span that it ends if the call ends there."""

    def __init__(self, span: Any = None) -> None:
        self.span = span
        self.is_running = True  # Tasks that start during the call keep a copy of its context
        self.usage: Optional[Dict[str, Any]] = None

    def add_span(self, span: Any) -> None:
        """Take a span of the instrumentation that starts here. The first one is the outermost."""
        if self.span is None:
            self.span = span

    def add_library_span(self, library_span: Any) -> None:
        """Take a span of the library that starts here. Only the first one is for this call."""
        if self.span is not None and not hasattr(self.span, _LIBRARY_SPAN_ID_FIELD):
            setattr(self.span, _LIBRARY_SPAN_ID_FIELD, library_span.get_span_context().span_id)

    @property
    def library_span_id(self) -> Optional[int]:
        return getattr(self.span, _LIBRARY_SPAN_ID_FIELD, None)

    def hand_over(self, library_span: Any, usage: Dict[str, Any]) -> bool:
        """Return whether the span with the messages gets the ``usage`` of the library's span, which just ended."""
        from netra.processors.root_instrument_filter_processor import ROOT_BLOCK_CANDIDATE_FIELD  # circular import

        span = self.span
        if (
            span is None
            or not self.is_running
            or self.library_span_id != library_span.context.span_id
            or not span.is_recording()
            or getattr(span, ROOT_BLOCK_CANDIDATE_FIELD, False)  # Not known before the export
            or is_blocked_by_name(span)
        ):
            return False
        self.usage = usage
        return True

    def take_usage(self, span: Any) -> Optional[Dict[str, Any]]:
        """Return the usage for ``span``, which just ended, if it was handed over."""
        if self.usage is None or self.span.get_span_context().span_id != span.context.span_id:
            return None
        usage, self.usage = self.usage, None
        return usage

    def finish(self, error: Optional[BaseException] = None) -> None:
        """End the span if it still has to get its usage, because the instrumentation leaves it open on cancellation.

        Args:
            error: What ended the call, if it didn't return. The end of a stream is not a failure.
        """
        self.is_running = False
        try:
            if self.usage is not None:
                if error is not None and not isinstance(error, (StopIteration, StopAsyncIteration)):
                    from netra.instrumentation.llm_common import record_failure  # circular import

                    record_failure(self.span, error)
                self.span.end()
        except Exception:
            logger.debug("Failed to end the span of an Anthropic call", exc_info=True)
        finally:
            self.span = self.usage = None  # Contexts copied during the call would keep the messages in memory


_current_call: ContextVar[Optional[InstrumentedCall]] = ContextVar("netra_anthropic_call", default=None)


def current_call() -> Optional[InstrumentedCall]:
    """Return the piece of the instrumentation's code that is running. Runs for every span."""
    call = _current_call.get()
    # While a call that finished still has its span, it is ending it
    return call if call is not None and (call.is_running or call.span is not None) else None


@contextmanager
def instrumented_call(span: Any = None) -> Iterator[None]:
    """Mark code of the instrumentation that ends ``span``, or the span it starts, if the call ends there."""
    call = InstrumentedCall(span)
    token = _current_call.set(call)
    try:
        yield
    except BaseException as error:
        call.finish(error)
        raise
    else:
        call.finish()
    finally:
        with suppress(ValueError):  # A coroutine closed from another context, which never had the call
            _current_call.reset(token)


def _create(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    with instrumented_call():
        return wrapped(*args, **kwargs)


async def _async_create(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    with instrumented_call():
        return await wrapped(*args, **kwargs)


def _stream_step(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    with instrumented_call(getattr(instance, "_span", None)):
        return wrapped(*args, **kwargs)


async def _async_stream_step(wrapped: Callable[..., Any], instance: Any, args: Any, kwargs: Any) -> Any:
    with instrumented_call(getattr(instance, "_span", None)):
        return await wrapped(*args, **kwargs)


_STREAM_STEPS: Mapping[str, Callable[..., Any]] = {
    # The library's span starts when the manager of a stream is entered
    "WrappedMessageStreamManager.__enter__": _stream_step,
    "WrappedAsyncMessageStreamManager.__aenter__": _async_stream_step,
    "AnthropicStream.__next__": _stream_step,
    "AnthropicAsyncStream.__anext__": _async_stream_step,
}


def install() -> None:
    """Mark the instrumentation's code, right after it was applied. Does nothing for a library without own spans."""
    instrumentation = sys.modules.get(_INSTRUMENTATION_MODULE)
    if instrumentation is None or _LIBRARY_TRACING_MODULE not in sys.modules:
        return

    for methods, wrapper in (("WRAPPED_METHODS", _create), ("WRAPPED_AMETHODS", _async_create)):
        for method in getattr(instrumentation, methods, ()):
            if method["method"] == "create":
                _wrap(method["package"], f"{method['object']}.create", wrapper)
    for name, wrapper in _STREAM_STEPS.items():
        _wrap(f"{_INSTRUMENTATION_MODULE}.streaming", name, wrapper)


def _wrap(module: str, name: str, wrapper: Callable[..., Any]) -> None:
    try:
        wrap_function_wrapper(module, name, wrapper)
    except (ImportError, AttributeError):
        # Another release, or a client whose extra is not installed. Its calls are counted on the library's span
        logger.debug("Could not wrap %s of %s", name, module, exc_info=True)
