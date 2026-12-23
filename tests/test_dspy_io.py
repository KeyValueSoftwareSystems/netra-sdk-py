"""Tests for the structured ``input``/``output`` built by the DSPy instrumentation."""

import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.instrumentation.libraries.dspy.utils import (
    extract_llm_input_messages,
    extract_llm_output_messages,
    get_llm_invocation_parameters,
)
from netra.instrumentation.libraries.dspy.wrappers import LMCallWrapper, ToolCallWrapper


def test_messages_become_input_entries():
    """LM call messages become entries with their roles."""
    messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}]

    assert json.loads(dict(extract_llm_input_messages({"messages": messages}))["input"]) == messages


def test_prompt_becomes_user_entry():
    """A string prompt becomes a single user entry."""
    assert json.loads(dict(extract_llm_input_messages({"prompt": "Hi"}))["input"]) == [
        {"role": "user", "content": "Hi"}
    ]


def test_string_completions_become_assistant_entries():
    """Each string completion becomes an assistant entry."""
    output = dict(extract_llm_output_messages(["Hello", "Hi"]))["output"]

    assert json.loads(output) == [{"role": "assistant", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]


def test_response_choices_become_assistant_entries():
    """A response object's choices become assistant entries carrying the finish reason."""
    response_dict = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}]}
    response = SimpleNamespace(choices=[], model_dump=lambda: response_dict)

    assert json.loads(dict(extract_llm_output_messages(response))["output"]) == [
        {"role": "assistant", "content": "Hello", "finish_reason": "stop"}
    ]


def test_list_content_is_recorded_as_json():
    """Message content made of parts is recorded as JSON, with inline base64 data replaced by a placeholder."""
    parts = [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]

    [entry] = json.loads(dict(extract_llm_input_messages({"messages": [{"role": "user", "content": parts}]}))["input"])

    assert json.loads(entry["content"]) == [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": {"url": "[image]"}},
    ]


class TestContentTracingOff:
    """With content tracing off, no prompt, completion or tool content is recorded; metadata still is."""

    @pytest.fixture(autouse=True)
    def content_off(self, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    @pytest.fixture
    def tracer_and_exporter(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider.get_tracer("test"), exporter

    def test_messages_are_not_extracted(self):
        response = SimpleNamespace(
            choices=[], model_dump=lambda: {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
        )

        assert list(extract_llm_input_messages({"messages": [{"role": "user", "content": "Hi"}]})) == []
        assert list(extract_llm_input_messages({"prompt": "Hi"})) == []
        assert list(extract_llm_output_messages(["Hello"])) == []
        assert list(extract_llm_output_messages(response)) == []

    def test_invocation_parameters_leave_out_prompt_and_messages(self):
        lm = SimpleNamespace(kwargs={"temperature": 0.2})

        params = get_llm_invocation_parameters(lm, {"prompt": "Hi", "messages": [], "max_tokens": 10})

        assert params == {"temperature": 0.2, "max_tokens": 10}

    def test_lm_span(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter

        def lm_call(prompt=None, messages=None, **kwargs):
            return ["Hello"]

        lm = SimpleNamespace(model="openai/gpt-4o-mini", kwargs={"temperature": 0.2})
        LMCallWrapper(tracer)(lm_call, lm, (), {"messages": [{"role": "user", "content": "Hi"}]})

        [span] = exporter.get_finished_spans()
        assert span.attributes["gen_ai.request.model"] == "openai/gpt-4o-mini"
        assert span.attributes["gen_ai.request.temperature"] == 0.2
        assert not {"input", "output", "gen_ai.request.input", "gen_ai.response.output"} & span.attributes.keys()
        assert "Hi" not in span.attributes["llm.headers"]

    def test_tool_span(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter

        def get_weather(city):
            return "20C"

        result = ToolCallWrapper(tracer)(get_weather, SimpleNamespace(name="get_weather"), (), {"city": "Paris"})

        assert result == "20C"
        [span] = exporter.get_finished_spans()
        assert span.attributes["dspy.tool.name"] == "get_weather"
        assert not {"gen_ai.request.input", "gen_ai.response.output"} & span.attributes.keys()
