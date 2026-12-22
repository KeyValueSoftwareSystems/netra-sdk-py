"""Tests for the structured ``input``/``output`` built by the Deepgram instrumentation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from netra.instrumentation.libraries.deepgram.utils import set_request_attributes, set_response_attributes


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def _alternatives(transcript):
    return SimpleNamespace(alternatives=[SimpleNamespace(transcript=transcript)])


def test_speak_text_becomes_input_entry():
    """Text to speak becomes a single input entry."""
    span = _span()

    set_request_attributes(span, {"text": "Hello there"})

    assert json.loads(span.attributes["input"]) == [{"role": "Input", "content": "Hello there"}]


def test_http_transcript_becomes_output_entry():
    """The first transcript of an HTTP response becomes the output entry."""
    span = _span()
    response = SimpleNamespace(results=SimpleNamespace(channels=[_alternatives("Hello there")]))

    set_response_attributes(span, response)

    assert json.loads(span.attributes["output"]) == [{"role": "Transcribed Text", "content": "Hello there"}]


def test_websocket_results_transcript_becomes_output_entry():
    """The transcript of a WebSocket ``Results`` event becomes the output entry."""
    span = _span()

    set_response_attributes(span, SimpleNamespace(type="Results", channel=_alternatives("Hi")))

    assert json.loads(span.attributes["output"]) == [{"role": "Transcribed Text", "content": "Hi"}]


def test_content_off_records_no_text(monkeypatch):
    """With content tracing off, input text and transcripts are left out; ids, durations and sentiment stay."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()
    results = SimpleNamespace(
        channels=[_alternatives("Hello there")],
        summary=SimpleNamespace(result="success", text="A greeting.", short="Hi."),
        topics=SimpleNamespace(segments=[{"text": "Hello there", "topics": []}]),
        intents=SimpleNamespace(segments=[{"text": "Hello there", "intents": []}]),
        sentiments=SimpleNamespace(average=SimpleNamespace(sentiment="positive", sentiment_score=0.8)),
    )
    response = SimpleNamespace(results=results, metadata=SimpleNamespace(request_id="req-1", duration=120))

    set_request_attributes(span, {"text": "Hello there"})
    set_request_attributes(span, {"request": {"text": "Analyse this"}})
    set_response_attributes(span, response)
    set_response_attributes(span, SimpleNamespace(type="Results", channel=_alternatives("Hi"), duration=1.5))
    set_response_attributes(span, SimpleNamespace(type="TurnInfo", transcript="Hi", turn_index=3))

    for key in (
        "input",
        "output",
        "gen_ai.response.summary.text",
        "gen_ai.response.summary.short",
        "gen_ai.response.topics",
        "gen_ai.response.intents",
    ):
        assert key not in span.attributes, key
    assert span.attributes["gen_ai.usage.prompt.character_count"] == len("Analyse this")
    assert span.attributes["gen_ai.response.summary.result"] == "success"
    assert span.attributes["gen_ai.response.sentiments.average"] == "positive"
    assert span.attributes["gen_ai.response.request_id"] == "req-1"
    assert span.attributes["gen_ai.audio.duration"] == 2
    assert span.attributes["deepgram.websocket.results.duration"] == 1.5
    assert span.attributes["deepgram.websocket.v2.turn_index"] == 3


def test_content_off_records_no_voice_agent_text(monkeypatch):
    """With content tracing off, voice-agent history, conversation, thinking and refused text are left out."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()

    set_response_attributes(span, SimpleNamespace(type="History", role="user", content="secret"))
    set_response_attributes(span, SimpleNamespace(type="ConversationText", role="assistant", content="secret"))
    set_response_attributes(span, SimpleNamespace(type="AgentThinking", content="secret"))
    set_response_attributes(span, SimpleNamespace(type="InjectionRefused", message="secret"))

    assert "secret" not in json.dumps(span.attributes)
    assert span.attributes["deepgram.agent.history.role"] == "user"
    assert span.attributes["deepgram.agent.conversation.role"] == "assistant"


def test_voice_agent_text_recorded_with_content_on():
    """With content tracing on, voice-agent text is recorded as before."""
    span = _span()

    set_response_attributes(span, SimpleNamespace(type="History", role="user", content="hello"))
    set_response_attributes(span, SimpleNamespace(type="AgentThinking", content="thinking"))
    set_response_attributes(span, SimpleNamespace(type="InjectionRefused", message="refused"))

    assert span.attributes["deepgram.agent.history.content"] == "hello"
    assert span.attributes["deepgram.agent.thinking.content"] == "thinking"
    assert span.attributes["deepgram.agent.injection_refused.message"] == "refused"
