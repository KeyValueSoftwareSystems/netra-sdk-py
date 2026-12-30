"""Tests for the structured ``input``/``output`` built by the Agno instrumentation."""

import asyncio
import gc
import json
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.instrumentation.libraries.agno import utils as agno_utils
from netra.instrumentation.libraries.agno import wrappers as agno_wrappers
from netra.instrumentation.libraries.agno.utils import format_messages_as_input, format_response_as_output

TOOL_CALLS = [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
    {"id": "c2", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
]
TOOL_CALL_ENTRIES = [
    {
        "role": "assistant",
        "content": json.dumps({"name": "get_weather", "arguments": '{"city": "Paris"}'}),
        "tool_call_id": "c1",
    },
    {"role": "assistant", "content": json.dumps({"name": "get_time", "arguments": "{}"}), "tool_call_id": "c2"},
]


def test_input_assistant_tool_calls_become_tool_call_entries():
    """An assistant message carrying only tool calls becomes one entry per call."""
    messages = [
        SimpleNamespace(role="system", content="Be brief"),
        SimpleNamespace(role="user", content="Weather and time in Paris?"),
        SimpleNamespace(role="assistant", content=None, tool_calls=TOOL_CALLS),
    ]

    assert json.loads(format_messages_as_input(messages)) == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Weather and time in Paris?"},
        *TOOL_CALL_ENTRIES,
    ]


def test_output_tool_calls_become_tool_call_entries():
    """A response with tool calls and no content becomes one entry per call."""
    response = SimpleNamespace(content=None, tool_calls=TOOL_CALLS)

    assert json.loads(format_response_as_output(response)) == TOOL_CALL_ENTRIES


def test_output_text_becomes_assistant_entry():
    """A response with text content becomes a single assistant entry."""
    response = SimpleNamespace(content="Sunny", tool_calls=None)

    assert json.loads(format_response_as_output(response)) == [{"role": "assistant", "content": "Sunny"}]


# --------------------------------------------------------------------------------------
# trace_content=False: no message content on any Agno span
# --------------------------------------------------------------------------------------

CONTENT_KEYS = ("input", "output", agno_utils.ATTR_MEMORY_INPUT, agno_utils.ATTR_AGENT_INSTRUCTIONS)


@pytest.fixture
def exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    exporter.tracer = provider.get_tracer("test")
    return exporter


@pytest.fixture
def content_off(monkeypatch):
    """Turn content tracing off, as ``Netra.init(trace_content=False)`` does."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")


def _agent():
    return SimpleNamespace(
        name="helper",
        description=None,
        model=SimpleNamespace(id="gpt-4o"),
        instructions=["Be brief"],
        tools=None,
    )


def _content_attrs(span):
    return {key: span.attributes[key] for key in CONTENT_KEYS if key in span.attributes}


def test_content_on_records_agent_input_output_and_instructions(exporter):
    """Control case: with content tracing on, the agent span carries input, output and instructions."""
    with exporter.tracer.start_as_current_span("agent") as span:
        agno_utils.set_request_attributes(span, _agent(), ("Hi",), {}, "agent")
        agno_utils.set_response_attributes(span, SimpleNamespace(content="Hello", run_id="run-1"))

    (span,) = exporter.get_finished_spans()
    assert set(_content_attrs(span)) == {"input", "output", agno_utils.ATTR_AGENT_INSTRUCTIONS}


def test_content_off_agent_span_keeps_metadata_only(exporter, content_off):
    """An agent run records its name, model and run id but no input, output or instructions."""
    with exporter.tracer.start_as_current_span("agent") as span:
        agno_utils.set_request_attributes(span, _agent(), ("Hi",), {}, "agent")
        output = agno_utils.set_response_attributes(span, SimpleNamespace(content="Hello", run_id="run-1"))
        agno_utils.update_active_span_with_system_prompt(
            [SimpleNamespace(role="system", content="Be brief"), SimpleNamespace(role="user", content="Hi")]
        )

    (span,) = exporter.get_finished_spans()
    assert _content_attrs(span) == {}
    assert span.attributes[agno_utils.ATTR_AGENT_NAME] == "helper"
    assert span.attributes[agno_utils.ATTR_AGENT_MODEL] == "gpt-4o"
    assert span.attributes[agno_utils.ATTR_RESPONSE_ID] == "run-1"
    # The returned text still feeds the streaming root-output capture, as before.
    assert json.loads(output) == [{"role": "assistant", "content": "Hello"}]


def test_content_off_memory_span_has_no_memory_input(content_off):
    """A memory operation records its operation and user but not the memory text."""
    attributes = agno_utils.extract_memory_attributes(
        SimpleNamespace(db=None, user_id="u1"), ("likes tea",), "add_user_memory"
    )

    assert attributes == {
        agno_utils.ATTR_MEMORY_OPERATION: "add_user_memory",
        agno_utils.ATTR_MEMORY_USER_ID: "u1",
    }


def test_content_off_llm_span_has_no_input_or_output(exporter, content_off):
    """The child LLM span records the model but not the messages or the response."""
    model = SimpleNamespace(id="gpt-4o")
    messages = [SimpleNamespace(role="system", content="Be brief"), SimpleNamespace(role="user", content="Hi")]
    wrapper = agno_wrappers.model_response_capture_wrapper(exporter.tracer)

    wrapper(lambda *a, **k: None, model, (messages, SimpleNamespace(content="Hello", tool_calls=None)), {})

    (span,) = exporter.get_finished_spans()
    assert _content_attrs(span) == {}
    assert span.attributes["gen_ai.request.model"] == "gpt-4o"


def _read_llm_stream(exporter, chunks):
    """Read a model stream that delivers ``chunks`` of (content, tool calls) to its end."""
    chunks = [SimpleNamespace(event="AssistantResponse", content=text, tool_calls=calls) for text, calls in chunks]
    stream = agno_wrappers.LlmSpanStreamingWrapper(span=exporter.tracer.start_span("gpt-4o"), response=iter(chunks))
    assert list(stream) == chunks
    return stream


def test_content_off_llm_stream_has_no_output(exporter, content_off):
    """A streamed LLM reply records no output, but still hands its text to root-output capture."""
    stream = _read_llm_stream(exporter, [("Hel", None), ("lo", None)])

    (span,) = exporter.get_finished_spans()
    assert _content_attrs(span) == {}
    assert stream._netra_output == "Hello"


class _Fragment:
    """A streamed tool-call fragment as an SDK model, like OpenAI's ``ChoiceDeltaToolCall``."""

    def __init__(self, **fields):
        self._fields = fields

    def model_dump(self):
        return self._fields


def _streamed_output(exporter, tool_calls):
    _read_llm_stream(exporter, [(None, [call]) for call in tool_calls])

    (span,) = exporter.get_finished_spans()
    return json.loads(span.attributes["output"])


def test_llm_stream_joins_tool_call_fragments_by_index(exporter):
    """OpenAI-style fragments of one streamed call become one entry with the full name and arguments."""
    fragments = [
        _Fragment(index=0, id="c1", type="function", function={"name": "get_weather", "arguments": ""}),
        _Fragment(index=0, id=None, type=None, function={"name": None, "arguments": '{"city": '}),
        _Fragment(index=1, id="c2", type="function", function={"name": "get_time", "arguments": "{}"}),
        _Fragment(index=0, id=None, type=None, function={"name": None, "arguments": '"Paris"}'}),
    ]

    assert _streamed_output(exporter, fragments) == TOOL_CALL_ENTRIES


def test_llm_stream_keeps_whole_tool_calls(exporter):
    """Calls streamed whole carry no index and stay one entry each."""
    assert _streamed_output(exporter, TOOL_CALLS) == TOOL_CALL_ENTRIES


def test_content_off_tool_span_has_no_arguments_or_result(exporter, content_off):
    """A tool call records its name but not its arguments or result."""
    function_call = SimpleNamespace(
        function=SimpleNamespace(name="get_weather", description=None),
        arguments={"city": "Paris"},
        call_id="c1",
    )
    wrapper = agno_wrappers.tool_execute_wrapper(exporter.tracer)

    wrapper(lambda *a, **k: "Sunny", function_call, (), {})

    (span,) = exporter.get_finished_spans()
    assert _content_attrs(span) == {}
    assert span.name == "get_weather"
    assert span.attributes[agno_utils.ATTR_TOOL_CALL_ID] == "c1"


def test_list_input_items_are_json_not_python_repr():
    """Non-dict items of a list input are recorded as JSON text, not Python repr."""
    assert json.loads(agno_utils.build_agent_input('["Hi", ["a", "b"]]')) == [
        {"role": "user", "content": "Hi"},
        {"role": "user", "content": '["a", "b"]'},
    ]


def test_input_assistant_text_and_tool_calls_are_both_kept():
    """An assistant message with text and tool calls records the text, then one entry per call."""
    messages = [SimpleNamespace(role="assistant", content="Let me check", tool_calls=TOOL_CALLS)]

    assert json.loads(format_messages_as_input(messages)) == [
        {"role": "assistant", "content": "Let me check"},
        *TOOL_CALL_ENTRIES,
    ]


def test_output_text_and_tool_calls_are_both_kept():
    """A response with text and tool calls records the text, then one entry per call."""
    response = SimpleNamespace(content="Let me check", tool_calls=TOOL_CALLS)

    assert json.loads(format_response_as_output(response)) == [
        {"role": "assistant", "content": "Let me check"},
        *TOOL_CALL_ENTRIES,
    ]


def test_llm_stream_keeps_text_and_tool_calls(exporter):
    """A stream that sends text and tool calls records both, and hands only the text to root-output capture."""
    stream = _read_llm_stream(exporter, [("Let me ", None), ("check", TOOL_CALLS)])

    (span,) = exporter.get_finished_spans()
    assert json.loads(span.attributes["output"]) == [
        {"role": "assistant", "content": "Let me check"},
        *TOOL_CALL_ENTRIES,
    ]
    assert stream._netra_output == "Let me check"


def test_input_tool_result_keeps_its_tool_call_id():
    """A tool message records the id of the call it answers."""
    messages = [
        SimpleNamespace(role="assistant", content=None, tool_calls=TOOL_CALLS[:1]),
        SimpleNamespace(role="tool", content="20C", tool_call_id="c1"),
    ]

    assert json.loads(format_messages_as_input(messages)) == [
        TOOL_CALL_ENTRIES[0],
        {"role": "tool", "content": "20C", "tool_call_id": "c1"},
    ]


@pytest.mark.parametrize("trace_content, recorded", [("true", "private note"), ("false", None)])
def test_agentos_request_context_follows_trace_content(exporter, monkeypatch, trace_content, recorded):
    """The bodies and the context an AgentOS caller sends are content; the session id is not."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", trace_content)
    body = json.dumps({"session_id": "s-1", "context": "private note"}).encode()

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        return None

    scope = {"type": "http", "method": "POST", "path": "/agents/a1/runs", "headers": [], "query_string": b""}
    middleware = agno_wrappers.AgentOSTracingMiddleware(app, SimpleNamespace(agents=[]), exporter.tracer)
    asyncio.run(middleware(scope, receive, send))

    (span,) = exporter.get_finished_spans()
    assert span.attributes.get("gen_ai.agno.agentos.context") == recorded
    assert ("input" in span.attributes, "output" in span.attributes) == (recorded is not None, recorded is not None)
    assert span.attributes[agno_utils.ATTR_AGENT_CONVERSATION_ID] == "s-1"


@pytest.mark.parametrize("trace_content, kept", [("true", True), ("false", False)])
def test_agentos_response_body_is_held_only_while_content_is_on(exporter, monkeypatch, trace_content, kept):
    """With content off, the middleware must not keep the response in memory."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", trace_content)
    released = []
    held = []

    class Body(bytes):
        """A response chunk that reports when nothing holds it any more."""

        def __del__(self):
            released.append(True)

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": Body(b"private reply"), "more_body": True})
        gc.collect()
        held.append(not released)

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        return None

    scope = {"type": "http", "method": "POST", "path": "/agents/a1/runs", "headers": [], "query_string": b""}
    middleware = agno_wrappers.AgentOSTracingMiddleware(app, SimpleNamespace(agents=[]), exporter.tracer)
    asyncio.run(middleware(scope, receive, send))

    assert held == [kept]
