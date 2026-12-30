import threading
from typing import Optional, Set

from opentelemetry import context as context_api
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.trace import Span, SpanContext

from netra.netra_logger import get_logger
from netra.processors.root_span_processor import RootSpanProcessor
from netra.processors.utils import replace_span_attributes

logger = get_logger(__name__)


class LlmTraceIdentifierSpanProcessor(SpanProcessor):  # type: ignore[misc]
    """
    Identifies and marks traces containing LLM calls for auto-evaluation.

    This processor monitors spans for LLM-related attributes and automatically
    marks the root span when an LLM call is detected within the trace.

    Thread-safe implementation using locks to protect shared state.

    Attributes:
        DEFAULT_REQUEST_MODEL_KEY: Default attribute key for request model.
        DEFAULT_RESPONSE_MODEL_KEY: Default attribute key for response model.
        DEFAULT_ROOT_MARKER_KEY: Default attribute key for marking root spans.
    """

    # Default attribute keys
    DEFAULT_REQUEST_MODEL_KEY = "gen_ai.request.model"
    DEFAULT_RESPONSE_MODEL_KEY = "gen_ai.response.model"
    DEFAULT_ROOT_MARKER_KEY = "netra.trace.llm.call"

    def __init__(
        self,
        request_model_attribute_key: str = DEFAULT_REQUEST_MODEL_KEY,
        response_model_attribute_key: str = DEFAULT_RESPONSE_MODEL_KEY,
        root_marker_attribute_key: str = DEFAULT_ROOT_MARKER_KEY,
    ) -> None:
        """
        Initialize the LLM trace identifier span processor.

        Args:
            request_model_attribute_key: Attribute key to identify request model in spans.
            response_model_attribute_key: Attribute key to identify response model in spans.
            root_marker_attribute_key: Attribute key to mark root spans containing LLM calls.

        Raises:
            ValueError: If any attribute key is empty.

        NOTE: This processor must be registered before RootSpanProcessor so that
        ``_is_root_span_ending`` can query the mapping before it is cleaned up by
        RootSpanProcessor.on_end.
        """

        self._request_model_key = request_model_attribute_key
        self._response_model_key = response_model_attribute_key
        self._root_marker_key = root_marker_attribute_key

        # Thread synchronization. Re-entrant, because garbage collection can end a span
        # while the lock is held (see ``RootSpanProcessor``).
        self._lock = threading.RLock()

        # Trace state tracking
        self._marked_traces: Set[int] = set()

    def on_start(
        self,
        span: Span,
        parent_context: Optional[context_api.Context] = None,
    ) -> None:
        """No-op. LLM attributes are only available once the span completes, so all processing is deferred to on_end.

        Args:
            span: The span that was started.
            parent_context: The parent context.
        """

    def on_end(self, span: ReadableSpan) -> None:
        """
        Handle span end events.

        Checks if the span contains LLM call attributes and marks the root span
        if found. Cleans up marked-trace state when the root span completes.

        Args:
            span: The span that has ended.
        """
        try:
            span_context = self._get_span_context(span)
            if span_context is None:
                return

            trace_id = span_context.trace_id

            if self._is_root_span_ending(trace_id, span_context.span_id):
                if self._pop_marked_trace(trace_id):
                    self._mark_ending_root_span(span)
                return

            if self._is_llm_span(span):
                self._mark_trace(trace_id)

        except Exception as e:
            logger.warning("Error processing span end: %s", e, exc_info=True)

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """
        Force flush any pending data.

        This processor doesn't buffer data, so this is a no-op that always succeeds.

        Args:
            timeout_millis: Maximum time to wait for flush in milliseconds (unused).

        Returns:
            Always returns True.
        """
        return True

    def shutdown(self) -> None:
        """
        Shutdown the processor and release all resources.

        Clears all internal state
        """
        with self._lock:
            self._marked_traces.clear()

    @staticmethod
    def _get_span_context(span: ReadableSpan) -> Optional[SpanContext]:
        """
        Safely extract span context from a span.

        Args:
            span: The span to extract context from.

        Returns:
            The span context, or None if unavailable.
        """
        try:
            return span.get_span_context()
        except Exception as e:
            logger.debug("Failed to get span context: %s", e)
            return None

    def _is_root_span_ending(self, trace_id: int, span_id: int) -> bool:
        """
        Check if the ending span is the root span for its trace.

        Args:
            trace_id: The trace ID to check.
            span_id: The span ID to check.

        Returns:
            True if this is the root span ending, False otherwise.
        """
        return RootSpanProcessor.is_root_span_for_trace(trace_id, span_id)

    def _is_llm_span(self, span: ReadableSpan) -> bool:
        """
        Determine if a span represents an LLM call.

        Args:
            span: The span to check.

        Returns:
            True if the span has LLM-related attributes, False otherwise.
        """
        attributes = getattr(span, "attributes", None)
        if attributes is None:
            return False

        has_request_model = self._request_model_key in attributes
        has_response_model = self._response_model_key in attributes

        return has_request_model or has_response_model

    def _mark_trace(self, trace_id: int) -> None:
        """
        Mark the root span of a trace as containing an LLM call, if it is still recording.

        Args:
            trace_id: The trace ID whose root span should be marked.
        """
        with self._lock:
            if trace_id in self._marked_traces:
                return

        root_span = RootSpanProcessor.get_root_span_by_trace_id(trace_id)
        if root_span is None or not root_span.is_recording():
            return

        with self._lock:
            self._marked_traces.add(trace_id)

        # ``set_attribute`` waits for the root span's own lock, which isn't re-entrant. When
        # garbage collection ended this span, the interrupted code on this thread may hold
        # it, so the root span is then marked only when it ends (``_mark_ending_root_span``).
        root_lock = getattr(root_span, "_lock", None)
        if root_lock is None or not root_lock.acquire(blocking=False):
            return
        root_lock.release()
        root_span.set_attribute(self._root_marker_key, True)

    def _pop_marked_trace(self, trace_id: int) -> bool:
        """
        Forget a completed trace.

        Args:
            trace_id: The trace ID to forget.

        Returns:
            True if the trace contained an LLM call, False otherwise.
        """
        with self._lock:
            is_marked = trace_id in self._marked_traces
            self._marked_traces.discard(trace_id)
        return is_marked

    def _mark_ending_root_span(self, span: ReadableSpan) -> None:
        """
        Mark an ending root span that couldn't be marked while it was recording.

        Args:
            span: The root span, as it will be handed to the exporter.
        """
        attributes = span.attributes or {}
        if self._root_marker_key not in attributes:
            replace_span_attributes(span, {**attributes, self._root_marker_key: True})
