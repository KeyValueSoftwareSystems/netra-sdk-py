"""Tests for the structured ``input``/``output`` built by the Cartesia instrumentation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from netra.instrumentation.libraries.cartesia.utils import set_request_attributes, set_response_attributes
from netra.instrumentation.libraries.cartesia.wrappers import SttWebsocketProxy


def _span():
    span = Mock(start_time=None)
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def test_transcript_becomes_input_entry():
    """The transcript to speak becomes a single input entry."""
    span = _span()

    set_request_attributes(span, {"model_id": "sonic-2", "transcript": "Hello there"})

    assert json.loads(span.attributes["input"]) == [{"role": "Input", "content": "Hello there"}]


def test_transcribed_text_becomes_output_entry():
    """A response's text becomes a single output entry."""
    span = _span()

    set_response_attributes(span, SimpleNamespace(text="Hello there", duration=None))

    assert json.loads(span.attributes["output"]) == [{"role": "Output", "content": "Hello there"}]


def test_content_off_records_no_transcript_text(monkeypatch):
    """With content tracing off, the transcript and the transcribed text are left out; counts and model stay."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()

    set_request_attributes(span, {"model_id": "sonic-2", "transcript": "Hello there"})
    set_response_attributes(span, SimpleNamespace(text="Hello there", duration=120))

    assert "input" not in span.attributes
    assert "output" not in span.attributes
    assert "gen_ai.response.text" not in span.attributes
    assert span.attributes["gen_ai.request.model"] == "sonic-2"
    assert span.attributes["gen_ai.usage.prompt.character_count"] == len("Hello there")
    assert span.attributes["gen_ai.audio.duration"] == 2


def _receive_stt_transcript(span):
    websocket = Mock()
    websocket.receive.return_value = iter([{"type": "transcript", "text": "Hi"}, {"type": "done"}])
    list(SttWebsocketProxy(websocket, span).receive())


def test_stt_websocket_transcript_becomes_output_entry():
    """The streamed STT transcript is written as the output entry at ``done``."""
    span = _span()

    _receive_stt_transcript(span)

    assert json.loads(span.attributes["output"]) == [{"role": "Output", "content": "Hi"}]


def test_content_off_stt_websocket_records_no_output(monkeypatch):
    """With content tracing off, the streamed STT transcript is not written at ``done``."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()

    _receive_stt_transcript(span)

    assert "output" not in span.attributes
