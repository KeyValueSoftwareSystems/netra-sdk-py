from typing import Any, Dict

from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.trace import Span

from netra.instrumentation.message_builder import build_messages
from netra.instrumentation.span_utils import should_send_prompts
from netra.netra_logger import get_logger

logger = get_logger(__name__)


def should_suppress_instrumentation() -> bool:
    """Check if instrumentation should be suppressed."""
    return context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is True


def set_request_attributes(span: Any, kwargs: Dict[str, Any]) -> None:
    """Set request attributes (model, parameters, prompts) for Elevenlabs."""

    if not span.is_recording():
        return

    if model_id := kwargs.get("model_id"):
        span.set_attribute("gen_ai.request.model", model_id)

    if transcript := kwargs.get("transcript"):
        set_transcript_attributes(span, len(transcript), str(transcript) if should_send_prompts() else "")

    if voice := kwargs.get("voice"):
        if isinstance(voice, dict):
            if mode := voice.get("mode"):
                span.set_attribute("gen_ai.request.voice.mode", mode)
            if voice_id := voice.get("id"):
                span.set_attribute("gen_ai.request.voice_id", voice_id)
    elif voice_id := kwargs.get("voice_id"):
        span.set_attribute("gen_ai.request.voice_id", voice_id)

    if output_format := kwargs.get("output_format"):
        if isinstance(output_format, dict):
            if container := output_format.get("container"):
                span.set_attribute("gen_ai.request.output_format.container", container)
            if encoding := output_format.get("encoding"):
                span.set_attribute("gen_ai.request.output_format.encoding", encoding)
            if sample_rate := output_format.get("sample_rate"):
                span.set_attribute("gen_ai.request.output_format.sample_rate", sample_rate)

    if language := kwargs.get("language"):
        span.set_attribute("gen_ai.request.language", language)


def set_transcript_attributes(span: Span, character_count: int, text: str) -> None:
    """Set the number of characters to speak, and the text itself unless it is empty."""
    span.set_attribute("gen_ai.usage.prompt.character_count", character_count)
    if text:
        span.set_attribute("input", build_messages([{"role": "Input", "content": text}]))


def set_response_attributes(span: Span, response: Any) -> None:
    """Set the response attributes for both dict & object response formats."""

    if not span.is_recording():
        return

    try:
        if isinstance(response, dict):
            span.set_attribute("gen_ai.response.type", response.get("type", "unknown"))
            if "duration" in response:
                span.set_attribute("gen_ai.audio.duration", response["duration"] / 60)

            return

        if hasattr(response, "__dict__"):
            span.set_attribute("gen_ai.response.type", "object")

            if hasattr(response, "duration") and response.duration:
                span.set_attribute("gen_ai.audio.duration", (response.duration) / 60)

            # ``text`` is a method on the audio responses of newer releases
            text = getattr(response, "text", None)
            if isinstance(text, str) and text and should_send_prompts():
                span.set_attribute("gen_ai.response.text", text)
                span.set_attribute("output", build_messages([{"role": "Output", "content": text}]))

            return

    except Exception as e:
        logger.error(f"Error setting response attributes for Cartesia STT: {e}")
