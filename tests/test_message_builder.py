"""Tests for the structured ``input``/``output`` message builders."""

import json

import pytest

from netra.instrumentation import message_builder
from netra.instrumentation.capture.bounded_capture import TRUNCATION_ELLIPSIS, TRUNCATION_MARKER_KEY
from netra.instrumentation.message_builder import (
    build_chat_input,
    build_completion_output,
    build_messages,
    build_response_api_input,
    content_text,
    merge_tool_call_deltas,
    order_tool_calls,
    tool_result_entry,
)

PNG_DATA_URL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
PDF_DATA_URL = "data:application/pdf;base64,JVBERi0xLjQKJcOkw7zDtsOfCjIgMCBvYmoKPDwvTGVuZ3RoIDMgMCBSPj4Kc3RyZWFtCg=="


@pytest.fixture
def attribute_limit(monkeypatch: pytest.MonkeyPatch):
    """Set the attribute length limit the builder fits its output to."""

    def set_limit(limit: int) -> None:
        monkeypatch.setattr(message_builder, "get_attribute_max_len", lambda: limit)

    return set_limit


@pytest.fixture
def content_limit(monkeypatch: pytest.MonkeyPatch):
    """Set the per-message content length limit."""

    def set_limit(limit: int) -> None:
        monkeypatch.setattr(message_builder, "get_conversation_max_len", lambda: limit)

    return set_limit


class TestBuildMessages:
    def test_small_payload_is_serialised_unchanged(self) -> None:
        entries = [{"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [{"id": "1"}]}]

        assert build_messages(entries) == json.dumps(entries)

    def test_oversized_content_is_capped_and_marked(self, content_limit) -> None:
        content_limit(10)

        entries = json.loads(build_messages([{"role": "user", "content": "x" * 50}, {"role": "user", "content": "ok"}]))

        assert entries[0]["content"] == "x" * (10 - len(TRUNCATION_ELLIPSIS)) + TRUNCATION_ELLIPSIS
        assert entries[0][TRUNCATION_MARKER_KEY] is True
        assert entries[1] == {"role": "user", "content": "ok"}

    def test_every_message_is_kept_in_place_and_shortened_to_fit(self, attribute_limit) -> None:
        attribute_limit(700)
        messages = [{"role": "user", "content": f"message {index} " + "x" * 40} for index in range(10)]

        serialised = build_messages(messages)
        entries = json.loads(serialised)

        assert len(serialised) <= 700
        assert [entry["role"] for entry in entries] == ["user"] * 10
        for index, entry in enumerate(entries):
            assert entry["content"].startswith(f"message {index} ")
            assert entry["content"].endswith(TRUNCATION_ELLIPSIS)
            assert entry[TRUNCATION_MARKER_KEY] is True

    def test_short_messages_stay_whole_when_a_long_one_is_shortened(self, attribute_limit) -> None:
        attribute_limit(300)
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "y" * 5000},
            {"role": "assistant", "content": "ok"},
        ]

        entries = json.loads(build_messages(messages))

        assert entries[0] == messages[0]
        assert entries[2] == messages[2]
        assert entries[1]["content"].startswith("yyy")
        assert entries[1][TRUNCATION_MARKER_KEY] is True

    def test_non_string_content_is_shortened_as_json_text(self, attribute_limit) -> None:
        attribute_limit(200)
        parts = [{"type": "text", "text": "z" * 500}]

        entries = json.loads(build_messages([{"role": "user", "content": parts}]))

        assert entries[0]["content"].startswith('[{"type": "text"')
        assert entries[0][TRUNCATION_MARKER_KEY] is True

    def test_newest_messages_are_kept_when_even_empty_contents_do_not_fit(self, attribute_limit) -> None:
        attribute_limit(150)
        messages = [{"role": "user", "content": f"m{index}"} for index in range(20)]

        serialised = build_messages(messages)
        entries = json.loads(serialised)

        assert len(serialised) <= 150
        assert 0 < len(entries) < 20
        assert [entry["content"] for entry in entries] == [f"m{index}" for index in range(20 - len(entries), 20)]

    def test_long_conversation_keeps_the_last_user_message_with_its_text(self) -> None:
        messages = [{"role": "assistant" if index % 2 else "user", "content": f"turn {index}"} for index in range(999)]
        messages.append({"role": "user", "content": "the current question"})

        serialised = build_messages(messages)
        entries = json.loads(serialised)

        assert len(serialised) <= message_builder.get_attribute_max_len()
        assert entries[-1] == {"role": "user", "content": "the current question"}

    def test_a_single_oversized_message_is_shortened_to_fit(self, attribute_limit) -> None:
        attribute_limit(100)

        serialised = build_messages([{"role": "user", "content": 'é\n"' * 100}])
        entries = json.loads(serialised)

        assert len(serialised) <= 100
        assert entries[0][TRUNCATION_MARKER_KEY] is True
        assert entries[0]["content"].endswith(TRUNCATION_ELLIPSIS)

    @pytest.mark.parametrize("limit", [2, 30, 75, 500, 2000])
    def test_output_is_always_valid_json_within_the_limit(self, attribute_limit, limit: int) -> None:
        attribute_limit(limit)
        entries = [{"role": "user", "content": '😀 \\ " é ' * 40}, {"role": "tool", "tool_calls": ["a"]}, "raw"] * 4

        serialised = build_messages(entries)

        assert len(serialised) <= limit
        assert isinstance(json.loads(serialised), list)

    @pytest.mark.parametrize("prefix_len", [3_000, 4_000, 8_000])
    def test_non_ascii_content_is_shortened_not_blanked(self, attribute_limit, prefix_len: int) -> None:
        """Escaped non-ASCII text is far wider than its length, so the cut is measured on the escaped form."""
        attribute_limit(50_000)
        system = {"role": "system", "content": "You are helpful."}
        long_text = "中" * prefix_len + "a" * 46_000

        serialised = build_messages([system, {"role": "user", "content": long_text}])
        entries = json.loads(serialised)

        assert len(serialised) <= 50_000
        assert entries[0] == system
        assert entries[1][TRUNCATION_MARKER_KEY] is True
        assert entries[1]["content"].startswith("中" * 100)
        assert entries[1]["content"].endswith(TRUNCATION_ELLIPSIS)

    def test_a_single_non_ascii_message_is_shortened_to_fit(self, attribute_limit) -> None:
        attribute_limit(1_000)

        serialised = build_messages([{"role": "user", "content": "😀" * 500 + "a" * 500}])
        (entry,) = json.loads(serialised)

        assert len(serialised) <= 1_000
        assert entry["content"].startswith("😀") and entry[TRUNCATION_MARKER_KEY] is True


class TestToJson:
    def test_sdk_models_and_unknown_objects_are_encoded_instead_of_raising(self) -> None:
        class Chunk:
            def model_dump(self) -> dict:
                return {"type": "text", "text": "hi"}

        class Opaque:
            def __str__(self) -> str:
                return "opaque"

        entries = json.loads(build_messages([{"role": "user", "content": [Chunk(), Opaque()]}]))

        assert entries == [{"role": "user", "content": [{"type": "text", "text": "hi"}, "opaque"]}]


class TestBuilders:
    def test_empty_inputs_return_none(self) -> None:
        assert build_chat_input([]) is None
        assert build_chat_input([{"role": "user", "content": None}]) is None
        assert build_response_api_input({}) is None
        assert build_completion_output({"data": [{"embedding": [0.1]}]}) is None
        assert build_completion_output(None) is None

    def test_legacy_text_completion_is_captured(self) -> None:
        output = build_completion_output({"choices": [{"text": "hello", "finish_reason": "stop"}]})

        assert json.loads(output) == [{"role": "assistant", "content": "hello", "finish_reason": "stop"}]

    def test_finish_reason_is_recorded_on_the_last_entry_of_each_choice(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "checking",
                        "tool_calls": [{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}],
                    },
                    "finish_reason": "tool_calls",
                },
                {"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"},
            ]
        }

        entries = json.loads(build_completion_output(response))

        assert [entry.get("finish_reason") for entry in entries] == [None, "tool_calls", "stop"]
        assert entries[1]["tool_call_id"] == "call_1"

    def test_responses_api_input_skips_reasoning_items(self) -> None:
        kwargs = {
            "instructions": "be brief",
            "input": [
                {"type": "reasoning", "summary": []},
                {"type": "function_call_output", "output": "42"},
                {"role": "user", "content": "and?"},
            ],
        }

        assert json.loads(build_response_api_input(kwargs)) == [
            {"role": "system", "content": "be brief"},
            {"role": "tool", "content": "42"},
            {"role": "user", "content": "and?"},
        ]

    def test_responses_api_tool_calls_carry_their_call_id(self) -> None:
        call = {"type": "function_call", "call_id": "call_9", "name": "lookup", "arguments": '{"id": 42}'}
        tool_call = {"role": "assistant", "content": json.dumps({"name": "lookup", "arguments": '{"id": 42}'})}

        inputs = json.loads(
            build_response_api_input(
                {"input": [call, {"type": "function_call_output", "call_id": "call_9", "output": "shipped"}]}
            )
        )
        outputs = json.loads(build_completion_output({"output": [call]}))

        assert inputs == [
            {**tool_call, "tool_call_id": "call_9"},
            {"role": "tool", "content": "shipped", "tool_call_id": "call_9"},
        ]
        assert outputs == [{**tool_call, "tool_call_id": "call_9"}]


class TestStructuredContent:
    def test_content_text_keeps_strings_and_encodes_the_rest_as_json(self) -> None:
        parts = [{"type": "text", "text": "Hi"}, {"type": "image_url", "image_url": {"url": PNG_DATA_URL}}]

        assert content_text("plain 'text'") == "plain 'text'"
        assert content_text("") == ""
        assert json.loads(content_text(parts)) == [
            {"type": "text", "text": "Hi"},
            {"type": "image_url", "image_url": {"url": "[image]"}},
        ]
        assert content_text({"a": 1}) == '{"a": 1}'

    def test_chat_list_content_is_json_with_inline_data_replaced(self) -> None:
        parts = [
            {"type": "text", "text": "Describe these."},
            {"type": "image_url", "image_url": {"url": PNG_DATA_URL}},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            {"type": "file", "file": {"filename": "a.pdf", "file_data": PDF_DATA_URL}},
            {"type": "input_audio", "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEA", "format": "wav"}},
        ]

        entries = json.loads(build_chat_input([{"role": "user", "content": parts}]))

        assert entries[0]["role"] == "user"
        assert json.loads(entries[0]["content"]) == [
            {"type": "text", "text": "Describe these."},
            {"type": "image_url", "image_url": {"url": "[image]"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            {"type": "file", "file": {"filename": "a.pdf", "file_data": "[file]"}},
            {"type": "input_audio", "input_audio": {"data": "[audio]", "format": "wav"}},
        ]
        assert parts[1]["image_url"]["url"] == PNG_DATA_URL, "the caller's message is left untouched"

    def test_base64_image_does_not_push_the_question_out_of_the_limit(self, attribute_limit) -> None:
        attribute_limit(400)
        huge_image = "data:image/png;base64," + "A" * 50_000
        parts = [{"type": "image_url", "image_url": {"url": huge_image}}, {"type": "text", "text": "What is this?"}]

        entries = json.loads(build_chat_input([{"role": "user", "content": parts}]))

        assert "What is this?" in entries[0]["content"]
        assert "AAAA" not in entries[0]["content"]

    def test_chat_string_content_is_unchanged(self) -> None:
        assert json.loads(build_chat_input([{"role": "user", "content": "it's {not} json"}])) == [
            {"role": "user", "content": "it's {not} json"}
        ]

    def test_responses_input_parts_and_list_tool_output_are_json(self) -> None:
        kwargs = {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {"type": "input_image", "image_url": PNG_DATA_URL},
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "input_image", "image_url": PNG_DATA_URL}],
                },
            ]
        }

        user, tool = json.loads(build_response_api_input(kwargs))

        assert json.loads(user["content"]) == [
            {"type": "input_text", "text": "What is this?"},
            {"type": "input_image", "image_url": "[image]"},
        ]
        assert tool == {
            "role": "tool",
            "content": json.dumps([{"type": "input_image", "image_url": "[image]"}]),
            "tool_call_id": "call_1",
        }

    def test_completion_list_content_is_json(self) -> None:
        response = {"choices": [{"message": {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]}}]}

        assert json.loads(build_completion_output(response)) == [
            {"role": "assistant", "content": json.dumps([{"type": "text", "text": "Hi"}])}
        ]

    def test_tool_result_entry_replaces_inline_data(self) -> None:
        assert tool_result_entry({"image": PNG_DATA_URL}, "c1") == {
            "role": "tool",
            "content": '{"image": "[image]"}',
            "tool_call_id": "c1",
        }
        assert tool_result_entry("20C")["content"] == "20C"


class TestStreamedToolCalls:
    def test_fragments_are_joined_per_index_and_ordered(self) -> None:
        message: dict = {"role": "assistant", "content": ""}
        merge_tool_call_deltas(message, [{"index": 1, "id": "c2", "function": {"name": "b", "arguments": "{}"}}])
        merge_tool_call_deltas(message, [{"index": 0, "id": "c1", "function": {"name": "a", "arguments": '{"x"'}}])
        merge_tool_call_deltas(message, [{"index": 0, "function": {"arguments": ": 1}"}}, "not a delta"])
        choices = [{"message": message}]

        order_tool_calls(choices)

        assert message["tool_calls"] == [
            {"id": "c1", "type": "function", "function": {"name": "a", "arguments": '{"x": 1}'}},
            {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
        ]
        order_tool_calls(choices)
        assert [call["id"] for call in message["tool_calls"]] == ["c1", "c2"]

    def test_a_fragment_with_a_new_id_starts_a_new_call(self) -> None:
        """Whole calls that repeat an index (Mistral) stay apart; dict arguments are encoded as JSON."""
        message: dict = {"role": "assistant", "content": ""}
        merge_tool_call_deltas(
            message,
            [
                {"index": 0, "id": "a", "function": {"name": "f", "arguments": {"x": 1}}},
                {"index": 0, "id": "b", "function": {"name": "g", "arguments": "{}"}},
                {"index": 0, "id": "b", "function": {"arguments": ""}},
            ],
        )

        order_tool_calls([{"message": message}])

        assert message["tool_calls"] == [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
        ]


class _SdkItem:
    """An SDK output item, like OpenAI's ``ResponseFunctionToolCall``."""

    def __init__(self, **fields: object) -> None:
        self._fields = fields

    def model_dump(self) -> dict:
        return self._fields


class TestResponsesSdkItemsAndFinishReason:
    def test_sdk_output_items_passed_back_as_input_are_kept(self) -> None:
        """``input_list += response.output`` adds SDK objects; the call is kept next to its result."""
        kwargs = {
            "input": [
                {"role": "user", "content": "Weather in Paris?"},
                _SdkItem(type="reasoning", id="rs_1", summary=[]),
                _SdkItem(type="function_call", call_id="call_1", name="get_weather", arguments='{"city": "Paris"}'),
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"},
            ]
        }

        assert json.loads(build_response_api_input(kwargs)) == [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "content": json.dumps({"name": "get_weather", "arguments": '{"city": "Paris"}'}),
                "tool_call_id": "call_1",
            },
            {"role": "tool", "content": "Sunny", "tool_call_id": "call_1"},
        ]

    @pytest.mark.parametrize(
        "choices",
        [
            [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
            [type("Choice", (), {"finish_reason": "content_filter"})()],
        ],
    )
    def test_finish_reason_is_set_on_the_span(self, choices: list) -> None:
        """The first choice's reason is recorded even when the reply is empty and has no output entry."""
        span = _RecordingSpan()

        message_builder.set_finish_reason(span, choices)

        reason = choices[0]["finish_reason"] if isinstance(choices[0], dict) else choices[0].finish_reason
        assert span.attributes == {
            "llm.response.finish_reason": reason,
            "gen_ai.response.finish_reason": reason,
        }

    @pytest.mark.parametrize("choices", [None, [], [{"message": {"content": "Hi"}}]])
    def test_no_finish_reason_sets_nothing(self, choices: object) -> None:
        span = _RecordingSpan()

        message_builder.set_finish_reason(span, choices)

        assert span.attributes == {}


class _RecordingSpan:
    def __init__(self) -> None:
        self.attributes: dict = {}

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value


CUSTOM_TOOL_CALL = {"type": "custom_tool_call", "call_id": "call_2", "name": "run_sql", "input": "SELECT 1"}
CUSTOM_TOOL_CALL_ENTRY = {
    "role": "assistant",
    "content": json.dumps({"name": "run_sql", "arguments": "SELECT 1"}),
    "tool_call_id": "call_2",
}


class TestRefusalsAndCustomTools:
    def test_chat_refusal_without_content_is_the_reply(self) -> None:
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": None, "refusal": "I can't help with that."},
                }
            ]
        }

        assert json.loads(build_completion_output(response)) == [
            {"role": "assistant", "content": "I can't help with that.", "finish_reason": "stop"}
        ]

    def test_chat_content_is_kept_over_refusal(self) -> None:
        response = {"choices": [{"message": {"role": "assistant", "content": "Hi", "refusal": None}}]}

        assert json.loads(build_completion_output(response)) == [{"role": "assistant", "content": "Hi"}]

    def test_responses_refusal_part_is_the_reply(self) -> None:
        refusal = {"type": "refusal", "refusal": "I can't help with that."}
        response = {"output": [{"type": "message", "role": "assistant", "content": [refusal]}]}

        assert json.loads(build_completion_output(response)) == [
            {"role": "assistant", "content": "I can't help with that."}
        ]

    def test_responses_custom_tool_call_output_item(self) -> None:
        text = {"type": "output_text", "text": "Running"}
        response = {"output": [{"type": "message", "content": [text]}, CUSTOM_TOOL_CALL]}

        assert json.loads(build_completion_output(response)) == [
            {"role": "assistant", "content": "Running"},
            CUSTOM_TOOL_CALL_ENTRY,
        ]

    def test_responses_input_custom_tool_call_and_output(self) -> None:
        items = [
            {"role": "user", "content": "Count rows"},
            _SdkItem(**CUSTOM_TOOL_CALL),
            {"type": "custom_tool_call_output", "call_id": "call_2", "output": "42"},
        ]

        assert json.loads(build_response_api_input({"input": items})) == [
            {"role": "user", "content": "Count rows"},
            CUSTOM_TOOL_CALL_ENTRY,
            {"role": "tool", "content": "42", "tool_call_id": "call_2"},
        ]


class TestResponsesIncompleteAndStreamOutput:
    @pytest.mark.parametrize("reason", ["max_output_tokens", "content_filter"])
    def test_incomplete_reason_is_set_on_the_span(self, reason: str) -> None:
        span = _RecordingSpan()

        message_builder.set_incomplete_reason(span, {"status": "incomplete", "incomplete_details": {"reason": reason}})

        assert span.attributes == {"llm.response.finish_reason": reason, "gen_ai.response.finish_reason": reason}

    @pytest.mark.parametrize("response", [{"status": "completed", "incomplete_details": None}, {"choices": []}])
    def test_complete_reply_sets_nothing(self, response: dict) -> None:
        span = _RecordingSpan()

        message_builder.set_incomplete_reason(span, response)

        assert span.attributes == {}

    def test_stream_output_keeps_text_and_tool_calls_and_skips_items_without_content(self) -> None:
        function_call = {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"}
        parts = [{"type": "output_text", "text": "Part one. "}, {"type": "output_text", "text": "Part two."}]
        response = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {"type": "reasoning", "summary": [], "content": None},
                {"type": "message", "role": "assistant", "content": parts},
                function_call,
                CUSTOM_TOOL_CALL,
            ],
        }
        complete_response: dict = {"choices": [], "model": ""}

        message_builder.collect_response_output(complete_response, response)

        assert complete_response == {
            "choices": [{"message": {"role": "assistant", "content": "Part one. Part two."}}],
            "model": "",
            "output": [function_call, CUSTOM_TOOL_CALL],
            "incomplete_details": {"reason": "max_output_tokens"},
        }

    def test_stream_output_plain_text_reply(self) -> None:
        response = {"status": "completed", "output": [{"type": "message", "content": [{"text": "Hello"}]}]}
        complete_response: dict = {"choices": [], "model": ""}

        message_builder.collect_response_output(complete_response, response)

        assert complete_response == {"choices": [{"message": {"role": "assistant", "content": "Hello"}}], "model": ""}
