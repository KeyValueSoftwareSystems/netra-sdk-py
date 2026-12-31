"""Tests for the structured ``input``/``output`` built by the Google ADK instrumentation."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.instrumentation.libraries.google_adk.utils import (
    extract_llm_request_attributes,
    extract_llm_response_attributes,
)
from netra.instrumentation.libraries.google_adk.wrappers import base_agent_run_async_wrapper, call_tool_async_wrapper


def _call(call_id, name, args):
    return {"role": "assistant", "content": json.dumps({"name": name, "arguments": args}), "tool_call_id": call_id}


def test_request_function_parts_become_tool_entries():
    """Function call and response parts become tool-call and tool-result entries."""
    request = {
        "model": "gemini-2.0-flash",
        "config": {"system_instruction": "Be brief"},
        "contents": [
            {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
            {
                "role": "model",
                "parts": [{"function_call": {"id": "c1", "name": "get_weather", "args": {"city": "Paris"}}}],
            },
            {
                "role": "user",
                "parts": [{"function_response": {"id": "c1", "name": "get_weather", "response": {"temp": 20}}}],
            },
            {"role": "model", "parts": [{"text": "It is 20C."}]},
        ],
    }

    assert json.loads(extract_llm_request_attributes(request)["input"]) == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Weather in Paris?"},
        _call("c1", "get_weather", {"city": "Paris"}),
        {"role": "tool", "content": json.dumps({"temp": 20}), "tool_call_id": "c1"},
        {"role": "assistant", "content": "It is 20C."},
    ]


def test_response_text_and_function_calls_become_separate_entries():
    """Response text becomes one assistant entry followed by one entry per function call."""
    parts = [
        SimpleNamespace(text="Checking both.", function_call=None),
        SimpleNamespace(text=None, function_call=SimpleNamespace(id="c1", name="get_weather", args={"city": "Paris"})),
        SimpleNamespace(text=None, function_call=SimpleNamespace(id="c2", name="get_weather", args={"city": "Rome"})),
    ]
    event = SimpleNamespace(content=SimpleNamespace(parts=parts))

    assert json.loads(extract_llm_response_attributes(event, [])["output"]) == [
        {"role": "assistant", "content": "Checking both."},
        _call("c1", "get_weather", {"city": "Paris"}),
        _call("c2", "get_weather", {"city": "Rome"}),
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

    def test_request_attributes_keep_metadata_only(self):
        request = {
            "model": "gemini-2.0-flash",
            "config": {"system_instruction": "Be brief", "temperature": 0.2},
            "contents": [{"role": "user", "parts": [{"text": "Weather in Paris?"}]}],
        }

        assert extract_llm_request_attributes(request) == {
            "gen_ai.request.model": "gemini-2.0-flash",
            "gen_ai.request.temperature": 0.2,
        }

    def test_response_attributes_keep_metadata_only(self):
        parts = [SimpleNamespace(text=None, function_call=SimpleNamespace(id="c1", name="f", args={"a": 1}))]
        event = SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason="STOP", model_version="gemini")

        attributes = extract_llm_response_attributes(event, ["Checking."])

        assert "output" not in attributes
        assert attributes["llm.response.finish_reason"] == "STOP"

    def test_agent_span(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        user_content = SimpleNamespace(parts=[SimpleNamespace(text="Weather in Paris?")])
        event = SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text="Sunny")]))

        async def run_async(invocation_context):
            yield event

        async def consume():
            agent = SimpleNamespace(name="weather", model="gemini-2.0-flash", instruction="Answer in one word.")
            agen = base_agent_run_async_wrapper(tracer)(
                run_async, agent, (SimpleNamespace(user_content=user_content),), {}
            )
            return [item async for item in agen]

        assert asyncio.run(consume()) == [event]
        [span] = exporter.get_finished_spans()
        assert span.attributes["gen_ai.agent.name"] == "weather"
        assert span.attributes["gen_ai.agent.model"] == "gemini-2.0-flash"
        assert not {"input", "output", "gen_ai.agent.instruction"} & span.attributes.keys()

    def test_tool_span(self, tracer_and_exporter):
        tracer, exporter = tracer_and_exporter
        tool = SimpleNamespace(name="get_weather", description="Get the weather")

        async def call_tool_async(tool, args, tool_context):
            return {"temp": 20}

        result = asyncio.run(
            call_tool_async_wrapper(tracer)(call_tool_async, None, (tool, {"city": "Paris"}, None), {})
        )

        assert result == {"temp": 20}
        [span] = exporter.get_finished_spans()
        assert span.attributes["gen_ai.tool.name"] == "get_weather"
        assert not {"input", "output"} & span.attributes.keys()


@pytest.mark.parametrize("trace_content, recorded", [("true", '{"reply": "Sunny"}'), ("false", None)])
def test_session_state_follows_trace_content(monkeypatch, trace_content, recorded):
    """Session state can hold agent replies, so it is content; the agent transfer is not."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", trace_content)
    actions = SimpleNamespace(state_delta={"reply": "Sunny"}, transfer_to_agent="billing")

    attributes = extract_llm_response_attributes(SimpleNamespace(actions=actions), [])

    assert attributes.get("gen_ai.actions.state_delta") == recorded
    assert attributes["gen_ai.actions.transfer_to_agent"] == "billing"
