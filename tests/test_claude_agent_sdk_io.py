"""Tests for the structured ``input``/``output`` built by the Claude Agent SDK instrumentation."""

import importlib
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

MODULE = "netra.instrumentation.libraries.claude_agent_sdk"
SDK_TYPES = (
    "AssistantMessage",
    "ClaudeAgentOptions",
    "ResultMessage",
    "SystemMessage",
    "TextBlock",
    "ThinkingBlock",
    "ToolResultBlock",
    "ToolUseBlock",
    "UserMessage",
)


@pytest.fixture
def utils():
    """Import the instrumentation utils with the ``claude_agent_sdk`` types stubbed out."""
    sdk = ModuleType("claude_agent_sdk")
    for name in SDK_TYPES:
        setattr(sdk, name, type(name, (SimpleNamespace,), {}))
    with patch.dict(sys.modules, {"claude_agent_sdk": sdk}):
        for name in [name for name in sys.modules if name.startswith(MODULE)]:
            del sys.modules[name]
        yield importlib.import_module(f"{MODULE}.utils")


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def _result(**fields):
    defaults = dict(
        structured_output=None,
        result=None,
        num_turns=None,
        session_id=None,
        stop_reason=None,
        is_error=False,
        permission_denials=None,
        errors=None,
    )
    return SimpleNamespace(**{**defaults, **fields})


def test_system_prompt_and_prompt_become_input_entries(utils):
    """The options' system prompt and the user prompt become system and user entries."""
    span = _span()
    options = utils.ClaudeAgentOptions(
        model="claude-sonnet",
        system_prompt="Be brief",
        permission_mode=None,
        max_turns=None,
        cwd=None,
        session_id=None,
        continue_conversation=None,
    )

    utils.set_request_attributes(span, "Hi", options)

    assert json.loads(span.attributes["input"]) == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
    ]


def test_result_text_becomes_assistant_entry(utils):
    """The final result text becomes a single assistant entry."""
    span = _span()

    utils.set_result_message_attributes(Mock(), span, _result(result="Done"))

    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Done"}]


def test_structured_output_takes_precedence_over_result(utils):
    """Structured output is JSON-encoded and used instead of the result text."""
    span = _span()

    utils.set_result_message_attributes(Mock(), span, _result(result="Done", structured_output={"answer": 42}))

    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": json.dumps({"answer": 42})}]


@pytest.fixture
def content_off(monkeypatch):
    """Turn content tracing off, as ``Netra.init(trace_content=False)`` does."""
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")


def test_content_off_records_no_request_input(utils, content_off):
    """With content tracing off the prompts are not recorded, but the model still is."""
    span = _span()
    options = utils.ClaudeAgentOptions(
        model="claude-sonnet",
        system_prompt="Be brief",
        permission_mode=None,
        max_turns=None,
        cwd=None,
        session_id=None,
        continue_conversation=None,
    )

    utils.set_request_attributes(span, "Hi", options)

    assert "input" not in span.attributes
    assert span.attributes["gen_ai.request.model"] == "claude-sonnet"


def test_content_off_records_no_result_output(utils, content_off):
    """With content tracing off the result, structured output and denied tool inputs are not recorded."""
    span = _span()
    message = _result(
        result="Done",
        structured_output={"answer": 42},
        permission_denials=[{"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}}],
        num_turns=3,
        session_id="session-1",
        stop_reason="end_turn",
    )

    utils.set_result_message_attributes(Mock(), span, message)

    assert "output" not in span.attributes
    assert utils.ATTR_CLAUDE_CODE_STRUCTURED_OUTPUT not in span.attributes
    assert utils.ATTR_CLAUDE_CODE_PERMISSION_DENIALS not in span.attributes
    assert span.attributes[utils.ATTR_CLAUDE_CODE_NUM_TURNS] == 3
    assert span.attributes[utils.ATTR_SESSION_ID] == "session-1"


def test_content_off_records_no_assistant_text_or_tool_io(utils, content_off):
    """With content tracing off text and tool spans keep their metadata but not the text, arguments or result."""
    spans = []

    def start_span(name, *args, **kwargs):
        span = _span()
        span.name = name
        spans.append(span)
        return span

    tracer = Mock()
    tracer.start_span.side_effect = start_span
    tracer.start_as_current_span.side_effect = lambda name, *a, **k: _Entered(start_span(name))
    message = utils.AssistantMessage(
        content=[
            utils.TextBlock(text="Let me check."),
            utils.ToolUseBlock(id="call-1", name="lookup", input={"q": "secret"}),
        ],
        model="claude-sonnet",
        message_id="msg-1",
        session_id=None,
        stop_reason=None,
        parent_tool_use_id=None,
        error=None,
    )

    with patch.object(utils, "record_span_timing"):
        utils.set_assistant_message_attributes(tracer, None, message)
        utils.set_user_message_attributes(
            tracer,
            None,
            utils.UserMessage(content=[utils.ToolResultBlock(tool_use_id="call-1", content="42", is_error=False)]),
        )

    text_span, tool_span = spans
    assert "output" not in text_span.attributes
    assert text_span.attributes["gen_ai.response.model"] == "claude-sonnet"
    assert "input" not in tool_span.attributes and "output" not in tool_span.attributes
    assert tool_span.attributes["gen_ai.tool.name"] == "lookup"
    assert tool_span.attributes["gen_ai.tool.call.id"] == "call-1"


class _Entered:
    """Context manager yielding a prepared span, standing in for ``start_as_current_span``."""

    def __init__(self, span):
        self.span = span

    def __enter__(self):
        return self.span

    def __exit__(self, *exc):
        return False
