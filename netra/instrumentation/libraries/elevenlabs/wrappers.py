from functools import partial
from typing import Any, Callable, Dict, Tuple

from opentelemetry.trace import Span, Tracer

from netra.instrumentation.libraries.elevenlabs.utils import (
    set_request_attributes,
    set_response_attributes,
    should_suppress_instrumentation,
)
from netra.instrumentation.llm_common import AsyncLLMStream, BaseLLMStream, LLMStream, atrace_call, trace_stream
from netra.instrumentation.span_utils import record_span_timing

CREATE_SPEECH_SPAN_NAME = "elevenlabs.create_speech"
CREATE_SPEECH_WITH_TIMESTAMPS_SPAN_NAME = "elevenlabs.create_speech_with_timestamp"
CREATE_SPEECH_STREAM_SPAN_NAME = "elevenlabs.create_speech_stream"
CREATE_SPEECH_STREAM_WITH_TIMESTAMPS_SPAN_NAME = "elevenlabs.create_speech_stream_with_timestamps"
CREATE_TRANSCRIPT_SPAN_NAME = "elevenlabs.create_transcript"
CREATE_DIALOGUE_SPAN_NAME = "elevenlabs.create_dialogue"
CREATE_DIALOGUE_STREAM_SPAN_NAME = "elevenlabs.create_dialogue_stream"
CREATE_DIALOGUE_WITH_TIMESTAMPS_SPAN_NAME = "elevenlabs.create_dialogue_with_timestamps"
CREATE_DIALOGUE_STREAM_WITH_TIMESTAMPS_SPAN_NAME = "elevenlabs.create_dialogue_stream_with_timestamps"
CREATE_MUSIC_SPAN_NAME = "elevenlabs.create_music"
CREATE_MUSIC_WITH_STREAM_SPAN_NAME = "elevenlabs.create_music_stream"
VOICE_CHANGER_SPAN_NAME = "elevenlabs.voice_changer"
VOICE_CHANGER_STREAM_SPAN_NAME = "elevenlabs.voice_changer_stream"
CREATE_SOUND_EFFECT_SPAN_NAME = "elevenlabs.create_sound_effect"
DESIGN_VOICE_SPAN_NAME = "elevenlabs.design_voice"
RESPONSE_DURATION = "elevenlabs.response.duration"


class _ElevenLabsStream(BaseLLMStream):
    """Chunk handling for ElevenLabs audio streams."""

    _duration_attribute = "gen_ai.response.duration"
    _chunk_event = None

    def _process_chunk(self, chunk: Any) -> None:
        if alignment := getattr(chunk, "alignment", None):
            self._self_span.add_event("elevenlabs.stream.alignment")
            if end_times := getattr(alignment, "character_end_times_seconds", None):
                self._self_span.set_attribute("gen_ai.audio.duration", end_times[-1] / 60)
        if getattr(chunk, "voice_segments", None):
            self._self_span.add_event("elevenlabs.stream.voice_segments")


class ElevenLabsStreamingWrapper(_ElevenLabsStream, LLMStream):
    """Wrapper for a sync audio stream."""


class ElevenLabsSpeechWrapper(ElevenLabsStreamingWrapper):
    """Wrapper for the audio of a sync method that isn't a streaming one, but returns an iterator too."""

    _duration_attribute = RESPONSE_DURATION


class ElevenLabsAsyncStreamingWrapper(_ElevenLabsStream, AsyncLLMStream):
    """Wrapper for an async audio stream."""


def _record_response(span: Span, response: Any) -> None:
    record_span_timing(span, RESPONSE_DURATION)
    set_response_attributes(span, response)


def _wrap_method(
    tracer: Tracer, span_name: str, request_type: str, system: str, wrap: Callable[[Span, Any], Any]
) -> Callable[..., Any]:
    """Return a wrapper for a method that is called without ``await``.

    Most of them return a generator, which sends the request when its first chunk is read.
    """

    def wrapper(wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return trace_stream(
            tracer,
            span_name,
            {"gen_ai.system": system, "gen_ai.request.type": request_type},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
            wrap,
        )

    return wrapper


def _wrap_speech(tracer: Tracer, span_name: str, request_type: str) -> Callable[..., Any]:
    return _wrap_method(tracer, span_name, request_type, "Elevenlabs", ElevenLabsSpeechWrapper)


def stream_dialogue_wrapper(tracer: Tracer, span_name: str, request_type: str) -> Callable[..., Any]:
    return _wrap_method(tracer, span_name, request_type, "ElevenLabs", ElevenLabsStreamingWrapper)


def create_speech_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_SPEECH_SPAN_NAME, "speech")


def create_speech_with_timestamp_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert_with_timestamps method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_SPEECH_WITH_TIMESTAMPS_SPAN_NAME, "speech")


def create_speech_stream_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the stream method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return stream_dialogue_wrapper(tracer, CREATE_SPEECH_STREAM_SPAN_NAME, "speech")


def create_speech_stream_with_timestamp_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the stream_with_timestamps method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return stream_dialogue_wrapper(tracer, CREATE_SPEECH_STREAM_WITH_TIMESTAMPS_SPAN_NAME, "speech")


def create_transcript_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_TRANSCRIPT_SPAN_NAME, "transcript")


def create_dialogue_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_DIALOGUE_SPAN_NAME, "dialogue")


def create_dialogue_with_timestamps_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert_with_timestamps method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_DIALOGUE_WITH_TIMESTAMPS_SPAN_NAME, "dialogue")


def create_dialogue_stream_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert_with_timestamps method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return stream_dialogue_wrapper(tracer, CREATE_DIALOGUE_STREAM_SPAN_NAME, "dialogue")


def create_dialogue_stream_with_timestamps_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert_with_timestamps method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return stream_dialogue_wrapper(tracer, CREATE_DIALOGUE_STREAM_WITH_TIMESTAMPS_SPAN_NAME, "dialogue")


def voice_changer_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, VOICE_CHANGER_SPAN_NAME, "voice_changer")


def voice_changer_stream_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the stream method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return stream_dialogue_wrapper(tracer, VOICE_CHANGER_STREAM_SPAN_NAME, "voice_changer")


def create_sound_effect_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """
    Wrap the convert method with OpenTelemetry instrumentation.

    Args:
        tracer: The OpenTelemetry tracer to use for instrumentation.
    """
    return _wrap_speech(tracer, CREATE_SOUND_EFFECT_SPAN_NAME, "sound_effect")


def _wrap_speech_async(tracer: Tracer, span_name: str, request_type: str) -> Callable[..., Any]:
    """Async version of _wrap_speech for non-streaming methods."""

    async def async_wrapper(
        wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)
        return await atrace_call(
            tracer,
            span_name,
            {"gen_ai.system": "Elevenlabs", "gen_ai.request.type": request_type},
            partial(wrapped, *args, **kwargs),
            lambda span: set_request_attributes(span, kwargs),
            _record_response,
        )

    return async_wrapper


def async_generator_wrapper(tracer: Tracer, span_name: str, request_type: str) -> Callable[..., Any]:
    """Wrapper for methods that return async generators directly (not async context managers)."""
    return _wrap_method(tracer, span_name, request_type, "ElevenLabs", ElevenLabsAsyncStreamingWrapper)


def create_speech_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for convert method."""
    return async_generator_wrapper(tracer, CREATE_SPEECH_SPAN_NAME, "speech")


def create_speech_with_timestamp_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for convert_with_timestamps method."""
    return _wrap_speech_async(tracer, CREATE_SPEECH_WITH_TIMESTAMPS_SPAN_NAME, "speech")


def create_speech_stream_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for stream method."""
    return async_generator_wrapper(tracer, CREATE_SPEECH_STREAM_SPAN_NAME, "speech")


def create_speech_stream_with_timestamp_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for stream_with_timestamps method."""
    return async_generator_wrapper(tracer, CREATE_SPEECH_STREAM_WITH_TIMESTAMPS_SPAN_NAME, "speech")


def create_transcript_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for transcript method."""
    return _wrap_speech_async(tracer, CREATE_TRANSCRIPT_SPAN_NAME, "transcript")


def create_dialogue_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for dialogue method."""
    return async_generator_wrapper(tracer, CREATE_DIALOGUE_SPAN_NAME, "dialogue")


def create_dialogue_with_timestamps_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for dialogue_with_timestamps method."""
    return _wrap_speech_async(tracer, CREATE_DIALOGUE_WITH_TIMESTAMPS_SPAN_NAME, "dialogue")


def create_dialogue_stream_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for dialogue_stream method."""
    return async_generator_wrapper(tracer, CREATE_DIALOGUE_STREAM_SPAN_NAME, "dialogue")


def create_dialogue_stream_with_timestamps_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for dialogue_stream_with_timestamps method."""
    return async_generator_wrapper(tracer, CREATE_DIALOGUE_STREAM_WITH_TIMESTAMPS_SPAN_NAME, "dialogue")


def voice_changer_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for voice_changer method."""
    return async_generator_wrapper(tracer, VOICE_CHANGER_SPAN_NAME, "voice_changer")


def voice_changer_stream_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for voice_changer_stream method."""
    return async_generator_wrapper(tracer, VOICE_CHANGER_STREAM_SPAN_NAME, "voice_changer")


def create_sound_effect_async_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Async wrapper for sound_effect method."""
    return async_generator_wrapper(tracer, CREATE_SOUND_EFFECT_SPAN_NAME, "sound_effect")
