"""One span for each context on a Cartesia text-to-speech connection.

An application can send the text of one utterance in many pieces that share a ``context_id``, such as
the tokens of an LLM reply. The span starts at the first piece and ends when the audio was received.
"""

import weakref
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from opentelemetry.trace import Span, SpanKind, Tracer, use_span

from netra.config import get_attribute_max_len
from netra.instrumentation.libraries.cartesia.utils import set_request_attributes, set_transcript_attributes
from netra.instrumentation.llm_common import (
    CANCELLED_ATTRIBUTE,
    TIME_TO_FIRST_TOKEN,
    ProviderError,
    record_failure,
    record_ok,
    record_safely,
)
from netra.instrumentation.span_utils import record_span_timing, should_send_prompts

TTS_WEBSOCKET_SPAN_NAME = "cartesia.tts.websocket"
RESPONSE_DURATION = "cartesia.response.duration"

# Contexts with an open span on one connection. An application that never finishes its contexts, or
# that parses the messages itself, would otherwise keep all of them until the connection closes.
MAX_OPEN_CONTEXTS = 256


class _SpokenContext:
    """What was sent and received for one context."""

    def __init__(self, tracer: Tracer, context_id: Any, request: Dict[str, Any]) -> None:
        self.context_id = context_id
        self.is_input_complete = False
        self.is_audio_complete = False
        self._has_audio = False
        self._character_count = 0
        self._pieces: List[str] = []
        self._room = get_attribute_max_len()
        self.span: Span = tracer.start_span(TTS_WEBSOCKET_SPAN_NAME, kind=SpanKind.CLIENT)
        # Without the text, which is recorded once all of it is known
        record_safely(set_request_attributes, self.span, {**request, "transcript": None})

    def add_text(self, transcript: str) -> None:
        self._character_count += len(transcript)
        if self._room > 0 and should_send_prompts():
            piece = transcript[: self._room]
            self._pieces.append(piece)
            self._room -= len(piece)

    def record_audio(self) -> None:
        if not self._has_audio:
            self._has_audio = True
            record_span_timing(self.span, TIME_TO_FIRST_TOKEN, record_event_timestamp=True)

    def finish(self, exc: Optional[BaseException]) -> None:
        try:
            record_safely(set_transcript_attributes, self.span, self._character_count, "".join(self._pieces))
            record_safely(record_span_timing, self.span, RESPONSE_DURATION)
            if self.is_audio_complete:
                record_ok(self.span)
            elif exc is not None:
                record_failure(self.span, exc)
            else:
                self.span.set_attribute(CANCELLED_ATTRIBUTE, True)
        finally:
            self.span.end()


class TtsContexts:
    """The contexts of one connection that have an open span, oldest first.

    Contexts end on the thread that sends, the one that receives, and any thread that runs the garbage
    collector. There is no lock: whoever removes a context from the list, which is atomic, ends its span.
    """

    def __init__(self) -> None:
        self._open: List[_SpokenContext] = []
        self._helpers: Dict[str, object] = {}

    @contextmanager
    def sending(self, tracer: Tracer, request: Dict[str, Any]) -> Iterator[None]:
        """Record ``request`` on the span of its context, which is current while the request is sent."""
        context_id, transcript = request.get("context_id"), str(request.get("transcript") or "")
        context = self._find(context_id, is_input_complete=False)
        if context is None and transcript:
            context = _SpokenContext(tracer, context_id, request)
            self._open.append(context)
            if len(self._open) > MAX_OPEN_CONTEXTS:
                self._end(self._open[0])
        if context is None:
            yield  # the end of a context that had no text
            return

        # Before sending, because the answer can be received on another thread before ``send`` returns
        if transcript:
            context.add_text(transcript)
            context.is_audio_complete = False
        context.is_input_complete = not request.get("continue")
        try:
            with use_span(context.span, record_exception=False, set_status_on_exception=False):
                yield
        except BaseException as e:
            self._end(context, e)
            raise
        # The audio of all text can have arrived before the application said that there is no more
        if context.is_input_complete and context.is_audio_complete:
            self._end(context)

    @contextmanager
    def cancelling(self, request: Dict[str, Any]) -> Iterator[None]:
        """End the spans of a context that the application cancels."""
        cancelled = [context for context in tuple(self._open) if context.context_id == request.get("context_id")]
        failure: Optional[BaseException] = None
        try:
            yield
        except BaseException as e:
            failure = e
            raise
        finally:
            for context in cancelled:
                self._end(context, failure)

    def record_event(self, event: Any) -> None:
        """Record a message that was received."""
        event_type, context_id = getattr(event, "type", None), getattr(event, "context_id", None)
        if event_type not in ("chunk", "done", "error"):
            return
        context = self._find(context_id)
        if context is None and context_id is None and len(self._open) == 1:
            context = self._find(self._open[0].context_id)  # an error of the connection
        if context is None:
            return
        if event_type == "chunk":
            context.record_audio()
        elif event_type == "error":
            message = getattr(event, "message", None) or getattr(event, "title", None)
            self._end(context, ProviderError(str(message or "Error generating audio")))
        else:
            context.is_audio_complete = True
            if context.is_input_complete:
                self._end(context)

    def follow(self, helper: Any, context_id: str) -> None:
        """End the span when ``helper``, which sends the text of a context, is dropped before its last piece."""
        # Tells the helper from a later one for the same id
        token = object()
        self._helpers[context_id] = token
        weakref.finalize(helper, self._drop_helper, context_id, token).atexit = False

    def _drop_helper(self, context_id: str, token: object) -> None:
        if self._helpers.get(context_id) is token:
            self._helpers.pop(context_id, None)
            context = self._find(context_id, is_input_complete=False)
            if context is not None:
                self._end(context)

    def end_all(self, exc: Optional[BaseException] = None) -> None:
        for context in tuple(self._open):
            self._end(context, exc)

    def _find(self, context_id: Any, is_input_complete: Optional[bool] = None) -> Optional[_SpokenContext]:
        """Return the oldest open context with this id, because the audio arrives in the order of the requests."""
        for context in tuple(self._open):
            if context.context_id == context_id and is_input_complete in (None, context.is_input_complete):
                return context
        return None

    def _end(self, context: _SpokenContext, exc: Optional[BaseException] = None) -> None:
        try:
            self._open.remove(context)
        except ValueError:
            return
        record_safely(context.finish, exc)

    def __del__(self) -> None:
        try:
            self.end_all()
        except Exception:
            pass
