"""Tests for the structured ``input``/``output`` built by the MistralAI instrumentation."""

import asyncio
import importlib
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from opentelemetry.semconv_ai import LLMRequestTypeValues

MODULE = "netra.instrumentation.libraries.mistralai"


@pytest.fixture
def mistral():
    """Import the instrumentation with the ``mistralai`` types it needs stubbed out."""
    sdk, models = ModuleType("mistralai"), ModuleType("mistralai.models")
    sdk.AssistantMessage = sdk.ChatCompletionChoice = sdk.UsageInfo = SimpleNamespace
    models.ChatCompletionResponse = SimpleNamespace
    with patch.dict(sys.modules, {"mistralai": sdk, "mistralai.models": models}):
        for name in [name for name in sys.modules if name.startswith(MODULE)]:
            del sys.modules[name]
        yield importlib.import_module(MODULE)


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def test_chat_input_keeps_roles_and_encodes_chunk_content(mistral):
    """Message objects keep their role and chunk-list content is JSON-encoded."""
    span = _span()
    chunks = [{"type": "text", "text": "Hi"}]
    messages = [SimpleNamespace(role="system", content="Be brief"), {"role": "user", "content": chunks}]

    mistral._set_input_attributes(span, LLMRequestTypeValues.CHAT, {}, {"messages": messages})

    assert json.loads(span.attributes["input"]) == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": json.dumps(chunks)},
    ]


def test_chat_output_encodes_chunk_content_with_finish_reason(mistral):
    """A choice with chunk-list content becomes one assistant entry carrying the finish reason."""
    span = _span()
    chunks = [{"type": "text", "text": "Hello"}]
    response = {"id": "r1", "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": chunks}}]}

    mistral._set_response_attributes(span, LLMRequestTypeValues.CHAT, response)

    assert json.loads(span.attributes["output"]) == [
        {"role": "assistant", "content": json.dumps(chunks), "finish_reason": "stop"}
    ]


def test_chat_output_from_response_object(mistral):
    """A response object (no ``.get``) still yields its id and output."""
    span = _span()
    message = SimpleNamespace(role="assistant", content="Hello")
    response = SimpleNamespace(id="r2", choices=[SimpleNamespace(finish_reason="stop", message=message)])

    mistral._set_response_attributes(span, LLMRequestTypeValues.CHAT, response)

    assert "r2" in span.attributes.values()
    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Hello", "finish_reason": "stop"}]


def test_chat_input_replaces_inline_data_in_chunks(mistral):
    """Base64 images and documents in chunks become placeholders; text chunks are kept as they are."""
    span = _span()
    chunks = [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": "data:image/png;base64," + "A" * 1_000},
        {"type": "document_url", "document_url": "data:application/pdf;base64," + "B" * 1_000},
    ]

    mistral._set_input_attributes(
        span, LLMRequestTypeValues.CHAT, {}, {"messages": [{"role": "user", "content": chunks}]}
    )

    (entry,) = json.loads(span.attributes["input"])
    assert json.loads(entry["content"]) == [
        {"type": "text", "text": "Describe this"},
        {"type": "image_url", "image_url": "[image]"},
        {"type": "document_url", "document_url": "[file]"},
    ]


class _SdkModel(SimpleNamespace):
    """A Mistral SDK (pydantic) model: fields as attributes and through ``model_dump``."""

    def model_dump(self):
        return {key: value.model_dump() if isinstance(value, _SdkModel) else value for key, value in vars(self).items()}


def _tool_call(call_id, name, arguments, index=0):
    """A tool call as the Mistral SDK returns it: arguments may be a dict or JSON text."""
    return _SdkModel(id=call_id, function=_SdkModel(name=name, arguments=arguments), index=index)


WEATHER_CALL = {"role": "assistant", "content": json.dumps({"name": "get_weather", "arguments": '{"city": "Paris"}'})}


def test_chat_input_records_tool_calls_and_tool_results(mistral):
    """An assistant turn's tool calls and the tool's result linked by its call id are both recorded."""
    span = _span()
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        SimpleNamespace(
            role="assistant", content=None, tool_calls=[_tool_call("c1", "get_weather", '{"city": "Paris"}')]
        ),
        {"role": "tool", "content": "Sunny", "tool_call_id": "c1"},
    ]

    mistral._set_input_attributes(span, LLMRequestTypeValues.CHAT, {}, {"messages": messages})

    assert json.loads(span.attributes["input"]) == [
        {"role": "user", "content": "Weather in Paris?"},
        {**WEATHER_CALL, "tool_call_id": "c1"},
        {"role": "tool", "content": "Sunny", "tool_call_id": "c1"},
    ]


def test_chat_output_records_tool_calls_with_finish_reason_on_the_last_entry(mistral):
    """A reply's text and tool calls are all recorded; the finish reason goes on the choice's last entry."""
    span = _span()
    message = SimpleNamespace(
        role="assistant", content="Checking", tool_calls=[_tool_call("c1", "get_weather", {"city": "Paris"})]
    )
    response = SimpleNamespace(id="r1", choices=[SimpleNamespace(finish_reason="tool_calls", message=message)])

    mistral._set_response_attributes(span, LLMRequestTypeValues.CHAT, response)

    assert json.loads(span.attributes["output"]) == [
        {"role": "assistant", "content": "Checking"},
        {
            "role": "assistant",
            "content": json.dumps({"name": "get_weather", "arguments": {"city": "Paris"}}),
            "tool_call_id": "c1",
            "finish_reason": "tool_calls",
        },
    ]


def _stream_event(delta, finish_reason=None):
    choice = SimpleNamespace(finish_reason=finish_reason, delta=delta)
    return SimpleNamespace(data=SimpleNamespace(id="r1", model="mistral-test", usage=None, choices=[choice]))


STREAMED_TOOL_CALLS = [
    _stream_event(SimpleNamespace(role="assistant", content="", tool_calls=None)),
    _stream_event(
        SimpleNamespace(
            role=None,
            content=None,
            tool_calls=[
                _tool_call("c1", "get_weather", {"city": "Paris"}),
                _tool_call("c2", "get_time", "{}"),
            ],
        ),
        "tool_calls",
    ),
]

STREAMED_OUTPUT = [
    {
        **WEATHER_CALL,
        "content": json.dumps({"name": "get_weather", "arguments": '{"city": "Paris"}'}),
        "tool_call_id": "c1",
    },
    {
        "role": "assistant",
        "content": json.dumps({"name": "get_time", "arguments": "{}"}),
        "tool_call_id": "c2",
        "finish_reason": "tool_calls",
    },
]


def test_stream_records_whole_tool_calls_that_share_an_index(mistral):
    """Mistral streams whole calls, each with index 0; every call is recorded on its own."""
    span = _span()

    events = list(mistral._accumulate_streaming_response(span, LLMRequestTypeValues.CHAT, iter(STREAMED_TOOL_CALLS)))

    assert events == STREAMED_TOOL_CALLS
    assert json.loads(span.attributes["output"]) == STREAMED_OUTPUT


def test_async_stream_records_tool_calls(mistral):
    """The async stream records tool calls the same way."""
    span = _span()

    async def events():
        for event in STREAMED_TOOL_CALLS:
            yield event

    async def consume():
        return [
            event async for event in mistral._aaccumulate_streaming_response(span, LLMRequestTypeValues.CHAT, events())
        ]

    assert asyncio.run(consume()) == STREAMED_TOOL_CALLS
    assert json.loads(span.attributes["output"]) == STREAMED_OUTPUT


def test_stream_with_thinking_and_text_chunks_records_the_text(mistral):
    """Magistral streams content as chunk lists; the text chunks are joined and thinking is left out."""
    span = _span()
    thinking = {"type": "thinking", "thinking": [{"type": "text", "text": "Let me think"}]}
    events = [
        _stream_event(SimpleNamespace(role="assistant", content=[thinking], tool_calls=None)),
        _stream_event(SimpleNamespace(role=None, content=[{"type": "text", "text": "The answer"}], tool_calls=None)),
        _stream_event(SimpleNamespace(role=None, content=" is 4.", tool_calls=None), "stop"),
    ]

    assert list(mistral._accumulate_streaming_response(span, LLMRequestTypeValues.CHAT, iter(events))) == events
    assert json.loads(span.attributes["output"]) == [
        {"role": "assistant", "content": "The answer is 4.", "finish_reason": "stop"}
    ]
