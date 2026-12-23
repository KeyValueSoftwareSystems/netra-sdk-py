"""Tests for the structured ``input``/``output`` built by the Cerebras instrumentation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

from opentelemetry.semconv_ai import LLMRequestTypeValues

from netra.instrumentation.libraries.cerebras.utils import set_request_attributes, set_response_attributes


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def test_chat_input_keeps_roles():
    """Chat messages become entries with their roles."""
    span = _span()
    messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}]

    set_request_attributes(span, LLMRequestTypeValues.CHAT, {"model": "llama3.1-8b", "messages": messages})

    assert json.loads(span.attributes["input"]) == messages


def test_completion_prompt_becomes_user_entry():
    """A completion prompt becomes a single user entry."""
    span = _span()

    set_request_attributes(span, LLMRequestTypeValues.COMPLETION, {"prompt": "Once upon"})

    assert json.loads(span.attributes["input"]) == [{"role": "user", "content": "Once upon"}]


def test_chat_output_from_response_object():
    """A response object's choice becomes an assistant entry carrying the finish reason."""
    span = _span()
    response_dict = {
        "id": "r1",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    }

    set_response_attributes(span, SimpleNamespace(model_dump=lambda: response_dict))

    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Hi", "finish_reason": "stop"}]


def test_content_off_records_no_input_or_output(monkeypatch):
    """With content tracing off, prompts and replies are left out but model, usage and id are kept."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()
    response_dict = {
        "id": "r1",
        "usage": {"total_tokens": 5},
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    }

    set_request_attributes(
        span, LLMRequestTypeValues.CHAT, {"model": "llama3.1-8b", "messages": [{"role": "user", "content": "Hi"}]}
    )
    set_request_attributes(span, LLMRequestTypeValues.COMPLETION, {"model": "llama3.1-8b", "prompt": "Once upon"})
    set_response_attributes(span, SimpleNamespace(model_dump=lambda: response_dict))

    assert "input" not in span.attributes
    assert "output" not in span.attributes
    assert span.attributes["gen_ai.request.model"] == "llama3.1-8b"
    assert span.attributes["llm.usage.total_tokens"] == 5
    assert span.attributes["gen_ai.response.id"] == "r1"
