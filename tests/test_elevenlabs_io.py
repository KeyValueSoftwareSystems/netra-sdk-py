"""Tests for the structured ``input``/``output`` built by the ElevenLabs instrumentation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from netra.instrumentation.libraries.elevenlabs.utils import set_request_attributes, set_response_attributes


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def test_text_becomes_input_entry():
    """Text to convert becomes a single input entry."""
    span = _span()

    set_request_attributes(span, {"text": "Hello there", "voice_id": "v1"})

    assert json.loads(span.attributes["input"]) == [{"role": "Input", "content": "Hello there"}]


def test_prompt_becomes_input_entry():
    """A generation prompt becomes a single input entry."""
    span = _span()

    set_request_attributes(span, {"prompt": "Calm piano"})

    assert json.loads(span.attributes["input"]) == [{"role": "Input", "content": "Calm piano"}]


def test_transcribed_text_becomes_output_entry():
    """A response's text becomes a single output entry."""
    span = _span()

    set_response_attributes(span, SimpleNamespace(text="Hello there"))

    assert json.loads(span.attributes["output"]) == [{"role": "Output", "content": "Hello there"}]


def test_content_off_records_no_text(monkeypatch):
    """With content tracing off, input/output text and neighbouring text are left out; counts and ids stay."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()

    set_request_attributes(
        span,
        {
            "model_id": "eleven_v3",
            "voice_id": "voice-1",
            "text": "Hello there",
            "previous_text": "Before.",
            "next_text": "After.",
        },
    )
    set_request_attributes(span, {"prompt": "A calm piano tune"})
    set_request_attributes(span, {"inputs": [{"text": "Hi"}, {"text": "Bye"}]})
    set_response_attributes(span, SimpleNamespace(text="Transcribed words"))

    assert "input" not in span.attributes
    assert "output" not in span.attributes
    assert "gen_ai.request.previous_text" not in span.attributes
    assert "gen_ai.request.next_text" not in span.attributes
    assert span.attributes["gen_ai.request.model"] == "eleven_v3"
    assert span.attributes["gen_ai.request.voice_id"] == "voice-1"
    assert span.attributes["gen_ai.usage.prompt.character_count"] == len("Transcribed words")
