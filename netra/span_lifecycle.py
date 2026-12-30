"""Building blocks for spans that stay open across several calls, such as those of generators and streams."""

from contextlib import contextmanager
from typing import Dict, Iterator

from opentelemetry import baggage
from opentelemetry import context as otel_context
from opentelemetry import trace

from .session_manager import ENTITY_CONTEXT_KEYS, SessionManager


class IterationContext:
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

    @contextmanager
    def captured(self) -> Iterator[None]:
        """
        Make the state current without taking anything from the calling thread, and keep no change.

        For code that ends the iteration from an unrelated place, such as garbage collection.
        """
        token = otel_context.attach(self._context)
        try:
            yield
        finally:
            otel_context.detach(token)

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


def exception_message(exc: BaseException) -> str:
    """Return ``str(exc)``, or a placeholder when the exception's own ``__str__`` raises."""
    try:
        return str(exc)
    except Exception:
        return "<exception str() failed>"


def add_exception_event(span: trace.Span, exc: BaseException, message: str) -> None:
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
