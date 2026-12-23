"""Tests for the structured ``input``/``output`` built by the Google GenAI instrumentation."""

import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.instrumentation.libraries.google_genai.utils import set_request_attributes, set_response_attributes
from netra.instrumentation.libraries.google_genai.wrappers import StreamingWrapper

WEATHER_CALL_ENTRY = {
    "role": "assistant",
    "content": json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}}),
    "tool_call_id": "fc_1",
}


@pytest.fixture(autouse=True)
def content_on(monkeypatch):
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")


@pytest.fixture
def tracer():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test")
    tracer.exporter = exporter
    return tracer


def _part(text=None, function_call=None, function_response=None):
    """A ``types.Part``: every field is present, unset ones are None."""
    return SimpleNamespace(text=text, thought=None, function_call=function_call, function_response=function_response)


def _call(name="get_weather", args=None, id="fc_1"):
    return SimpleNamespace(name=name, args={"city": "Paris"} if args is None else args, id=id)


def _usage():
    return SimpleNamespace(
        total_token_count=3,
        candidates_token_count=1,
        thoughts_token_count=None,
        cached_content_token_count=None,
        prompt_token_count=2,
    )


def _recorded(tracer, record):
    span = tracer.start_span("gemini")
    record(span)
    span.end()
    (finished,) = tracer.exporter.get_finished_spans()
    return finished.attributes


def test_request_function_calls_and_results_are_entries(tracer):
    """Function calls and results in ``contents`` become tool-call and tool-result entries."""
    contents = [
        SimpleNamespace(role="user", parts=[_part(text="Weather in Paris?")]),
        SimpleNamespace(role="model", parts=[_part(text="Let me check"), _part(function_call=_call())]),
        SimpleNamespace(
            role="user",
            parts=[_part(function_response=SimpleNamespace(name="get_weather", response={"temp": 21}, id="fc_1"))],
        ),
    ]

    attributes = _recorded(tracer, lambda span: set_request_attributes(span, (), {"contents": contents}))

    assert json.loads(attributes["input"]) == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "model", "content": "Let me check"},
        WEATHER_CALL_ENTRY,
        {"role": "tool", "content": json.dumps({"temp": 21}), "tool_call_id": "fc_1"},
    ]


def test_request_bare_part_with_a_function_call_is_kept(tracer):
    """A ``Part`` passed straight in ``contents`` keeps its function call."""
    contents = [_part(function_call=_call())]

    attributes = _recorded(tracer, lambda span: set_request_attributes(span, (), {"contents": contents}))

    assert json.loads(attributes["input"]) == [WEATHER_CALL_ENTRY]


def test_response_with_only_a_function_call_has_output(tracer):
    """A reply that is only a function call records a tool-call entry; a call without args gets ``{}``."""
    parts = [_part(function_call=_call()), _part(function_call=SimpleNamespace(name="get_time", args=None, id=None))]
    response = SimpleNamespace(
        usage_metadata=_usage(), candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))]
    )

    attributes = _recorded(tracer, lambda span: set_response_attributes(span, response))

    assert json.loads(attributes["output"]) == [
        WEATHER_CALL_ENTRY,
        {"role": "assistant", "content": json.dumps({"name": "get_time", "arguments": {}})},
    ]


def test_response_text_then_function_call(tracer):
    parts = [_part(text="Let me check"), _part(function_call=_call())]
    response = SimpleNamespace(
        usage_metadata=_usage(), candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))]
    )

    attributes = _recorded(tracer, lambda span: set_response_attributes(span, response))

    assert json.loads(attributes["output"]) == [{"role": "assistant", "content": "Let me check"}, WEATHER_CALL_ENTRY]


def test_stream_records_function_calls(tracer):
    """Function calls streamed in their own chunks are recorded after the streamed text."""
    chunks = [
        SimpleNamespace(text="Let me check", function_calls=None, usage_metadata=_usage()),
        SimpleNamespace(text=None, function_calls=[_call()], usage_metadata=_usage()),
    ]
    span = tracer.start_span("gemini")

    list(StreamingWrapper(span, iter(chunks)))

    (finished,) = tracer.exporter.get_finished_spans()
    assert json.loads(finished.attributes["output"]) == [
        {"role": "assistant", "content": "Let me check"},
        WEATHER_CALL_ENTRY,
    ]
