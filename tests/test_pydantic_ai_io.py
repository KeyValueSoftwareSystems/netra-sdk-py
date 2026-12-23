"""Tests for the structured ``input``/``output`` built by the pydantic_ai and pydantic_ai_slim instrumentations."""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


class UserPromptNode(SimpleNamespace):
    pass


class ModelRequestNode(SimpleNamespace):
    pass


class CallToolsNode(SimpleNamespace):
    pass


@pytest.fixture(params=["pydantic_ai", "pydantic_ai_slim"])
def utils(request):
    """Return the utils module of each pydantic_ai instrumentation variant."""
    return importlib.import_module(f"netra.instrumentation.libraries.{request.param}.utils")


def _span():
    span = Mock()
    span.attributes = {}
    span.set_attribute.side_effect = span.attributes.__setitem__
    return span


def test_user_prompt_node_becomes_user_entry(utils):
    """The user prompt becomes a single user entry."""
    span = _span()

    utils.set_node_attributes(span, UserPromptNode(user_prompt="Weather in Paris?"))

    assert json.loads(span.attributes["input"]) == [{"role": "user", "content": "Weather in Paris?"}]


def test_model_request_parts_map_part_kinds_to_roles(utils):
    """Request parts map their part kind to a role, and tool returns keep their call id."""
    span = _span()
    parts = [
        SimpleNamespace(part_kind="system-prompt", content="Be brief"),
        SimpleNamespace(part_kind="user-prompt", content="Weather in Paris?"),
        SimpleNamespace(part_kind="tool-return", content="20C", tool_name="get_weather", tool_call_id="c1"),
    ]

    utils.set_node_attributes(span, ModelRequestNode(request=SimpleNamespace(parts=parts)))

    assert json.loads(span.attributes["input"]) == [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "tool", "content": "20C", "tool_call_id": "c1"},
    ]


def test_call_tools_text_part_becomes_assistant_entry(utils):
    """A text part of the model response becomes an assistant entry."""
    span = _span()
    response = SimpleNamespace(parts=[SimpleNamespace(part_kind="text", content="Sunny")])

    utils.set_node_attributes(span, CallToolsNode(model_response=response))

    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Sunny"}]


def test_run_result_output_becomes_assistant_entry(utils):
    """A run result's output becomes a single assistant entry."""
    span = _span()

    utils.set_pydantic_response_attributes(span, SimpleNamespace(output="Done"))

    assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Done"}]


class EndNode(SimpleNamespace):
    pass


def test_list_user_prompt_is_recorded_as_json(utils):
    """A user prompt made of parts is recorded as JSON, with inline base64 data replaced by a placeholder."""
    span = _span()
    prompt = ["Describe this", {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]

    utils.set_node_attributes(span, UserPromptNode(user_prompt=prompt))

    [entry] = json.loads(span.attributes["input"])
    assert json.loads(entry["content"]) == [
        "Describe this",
        {"type": "image_url", "image_url": {"url": "[image]"}},
    ]


def test_structured_tool_return_is_recorded_as_json(utils):
    """A tool return holding a dict is recorded as JSON rather than Python repr."""
    span = _span()
    parts = [SimpleNamespace(part_kind="tool-return", content={"temp": 20}, tool_call_id="c1")]

    utils.set_node_attributes(span, ModelRequestNode(request=SimpleNamespace(parts=parts)))

    assert json.loads(span.attributes["input"]) == [{"role": "tool", "content": '{"temp": 20}', "tool_call_id": "c1"}]


class TestContentTracingOff:
    """With content tracing off, no prompt, completion or tool content is recorded; metadata still is."""

    @pytest.fixture(autouse=True)
    def content_off(self, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def test_user_prompt_node(self, utils):
        span = _span()

        utils.set_node_attributes(
            span, UserPromptNode(user_prompt="secret", instructions="be terse", system_prompts=["sys"])
        )

        assert span.attributes == {
            "pydantic_ai.node.type": "UserPromptNode",
            "pydantic_ai.system_prompts_count": "1",
        }

    def test_model_request_node(self, utils):
        span = _span()
        parts = [SimpleNamespace(part_kind="tool-return", content="20C", args="{}", tool_name="get_weather")]

        utils.set_node_attributes(span, ModelRequestNode(request=SimpleNamespace(parts=parts, model_name="m")))

        assert "input" not in span.attributes
        assert not any(key.endswith((".content", ".args")) for key in span.attributes)
        assert span.attributes["pydantic_ai.request.parts.0.tool_name"] == "get_weather"
        assert span.attributes["pydantic_ai.request.model_name"] == "m"

    def test_call_tools_node(self, utils):
        span = _span()
        response = SimpleNamespace(
            parts=[SimpleNamespace(content="Sunny", args='{"city": "Paris"}')], model_name="gpt-4o"
        )

        utils.set_node_attributes(span, CallToolsNode(model_response=response, tool_results=["20C"]))

        assert "output" not in span.attributes
        assert not any(key.endswith((".content", ".args")) or ".tool_results." in key for key in span.attributes)
        assert span.attributes["gen_ai.response.model"] == "gpt-4o"
        assert span.attributes["pydantic_ai.tool_results_count"] == "1"

    def test_end_node_and_run_result(self, utils):
        span = _span()

        utils.set_node_attributes(span, EndNode(data=SimpleNamespace(output="Done", cost=0.5)))
        utils.set_pydantic_response_attributes(span, SimpleNamespace(output="Done", model_name="gpt-4o"))

        assert "output" not in span.attributes
        assert "pydantic_ai.final_output" not in span.attributes
        assert span.attributes["pydantic_ai.cost"] == "0.5"
        assert span.attributes["gen_ai.response.model"] == "gpt-4o"

    def test_tool_function_wrapper(self):
        from netra.instrumentation.libraries.pydantic_ai.wrappers import tool_function_wrapper

        span = _span()
        tracer = Mock()
        tracer.start_as_current_span.return_value.__enter__ = Mock(return_value=span)
        tracer.start_as_current_span.return_value.__exit__ = Mock(return_value=False)

        def get_weather(city, unit):
            return "20C"

        result = tool_function_wrapper(tracer)(get_weather, None, ("Paris",), {"unit": "C"})

        assert result == "20C"
        assert span.attributes["tool.name"] == "get_weather"
        assert not {"tool.args", "tool.kwargs", "tool.result"} & span.attributes.keys()
