"""Streamed replies in the Groq, LiteLLM and Cerebras stream wrappers: tool-call deltas become output entries."""

import asyncio
import json
from typing import Any, Dict, List
from unittest.mock import Mock

import pytest
from opentelemetry.semconv_ai import SpanAttributes

from netra.instrumentation.libraries.cerebras import wrappers as cerebras_wrappers
from netra.instrumentation.libraries.groq import wrappers as groq_wrappers
from netra.instrumentation.libraries.litellm import wrappers as litellm_wrappers

WRAPPER_MODULES = [groq_wrappers, litellm_wrappers, cerebras_wrappers]
REQUEST = {"model": "m", "messages": [{"role": "user", "content": "Weather and time in Paris?"}], "stream": True}

TOOL_CALL_CHUNKS: List[Dict[str, Any]] = [
    {
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": ""},
                        }
                    ],
                },
            }
        ],
    },
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": '}}]}}]},
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '"Paris"}'}},
                        {
                            "index": 1,
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "get_time", "arguments": "{}"},
                        },
                    ]
                },
            }
        ],
    },
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": {"total_tokens": 9}},
]

TEXT_CHUNKS: List[Dict[str, Any]] = [
    {"model": "m", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello"}}]},
    {"choices": [{"index": 0, "delta": {"content": " world"}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
]

TOOL_CALL_OUTPUT = [
    {
        "role": "assistant",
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
TEXT_OUTPUT = [{"role": "assistant", "content": "Hello world", "finish_reason": "stop"}]


def _span() -> Mock:
    span = Mock(start_time=0)
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


class _Stream:
    """Stands in for an SDK stream object (the wrappers keep their state on the proxied object)."""

    def __init__(self, chunks: List[Dict[str, Any]]) -> None:
        self._chunks = iter(chunks)

    def __next__(self) -> Dict[str, Any]:
        return next(self._chunks)

    async def __anext__(self) -> Dict[str, Any]:
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration from None


def _drain_sync(module: Any, span: Mock, chunks: List[Dict[str, Any]]) -> Any:
    stream = module.StreamingWrapper(span=span, response=_Stream(chunks), request_kwargs=REQUEST)
    assert list(stream) == chunks
    return stream


def _drain_async(module: Any, span: Mock, chunks: List[Dict[str, Any]]) -> Any:
    stream = module.AsyncStreamingWrapper(span=span, response=_Stream(chunks), request_kwargs=REQUEST)

    async def drain() -> List[Any]:
        return [chunk async for chunk in stream]

    assert asyncio.run(drain()) == chunks
    return stream


DRAINERS = [_drain_sync, _drain_async]


@pytest.mark.parametrize("drain", DRAINERS, ids=["sync", "async"])
@pytest.mark.parametrize("module", WRAPPER_MODULES, ids=["groq", "litellm", "cerebras"])
def test_tool_call_only_stream_records_tool_call_entries(module: Any, drain: Any) -> None:
    """Tool-call deltas are joined per call index, with the call ids and the choice's finish reason."""
    span = _span()

    drain(module, span, TOOL_CALL_CHUNKS)

    assert json.loads(span.attributes["output"]) == TOOL_CALL_OUTPUT
    span.end.assert_called_once()


@pytest.mark.parametrize("drain", DRAINERS, ids=["sync", "async"])
@pytest.mark.parametrize("module", WRAPPER_MODULES, ids=["groq", "litellm", "cerebras"])
def test_text_stream_output_unchanged(module: Any, drain: Any) -> None:
    """A text-only stream still records one assistant entry and its joined text."""
    span = _span()

    stream = drain(module, span, TEXT_CHUNKS)

    assert json.loads(span.attributes["output"]) == TEXT_OUTPUT
    assert stream._netra_output == "Hello world"


@pytest.mark.parametrize("module", WRAPPER_MODULES, ids=["groq", "litellm", "cerebras"])
def test_tool_call_stream_records_no_output_with_content_off(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """With content tracing off the streamed tool calls are not recorded, but usage still is."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    span = _span()

    _drain_sync(module, span, TOOL_CALL_CHUNKS)

    assert "output" not in span.attributes
    assert span.attributes[SpanAttributes.LLM_USAGE_TOTAL_TOKENS] == 9
