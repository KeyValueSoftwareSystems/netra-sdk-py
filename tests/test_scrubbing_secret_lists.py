"""A list under a secret attribute name is hidden like a scalar is."""

import json

import pytest
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.processors.scrubbing_span_processor import ScrubbingSpanProcessor

HIDDEN = "[SCRUBBED]"


def _export_with_scrubbing(key, value):
    """Return what the exporter receives for one attribute recorded with scrubbing on."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ScrubbingSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    provider.get_tracer("test").start_span("call", attributes={key: value}).end()
    spans = exporter.get_finished_spans()
    exported = spans[0].attributes[key]
    # The attribute must still be one that OTLP can carry. OTel 1.41 can't encode a list holding None, scrubbed or not.
    if isinstance(exported, str) or None not in exported:
        (encoded,) = encode_spans(spans).resource_spans[0].scope_spans[0].spans[0].attributes
        kinds = {item.WhichOneof("value") for item in encoded.value.array_value.values}
        assert len(kinds) <= 1, "OTel arrays hold one type"
    return exported


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "access_tokens",
        "accessTokens",
        "github_token",
        "otp_tokens",
        "passwords",
        "db.credentials",
        "http.request.header.authorization",
        "http.request.header.cookie",
        "http.response.header.set_cookie",
    ],
)
@pytest.mark.parametrize("value", [["hunter2"], ("hunter2", "fakevalue123"), ["123456"], [123456], [1.5], [True]])
def test_every_item_is_hidden_under_a_secret_name(key, value):
    assert _export_with_scrubbing(key, value) == (HIDDEN,) * len(value)


def test_empty_list_under_a_secret_name_stays_empty():
    assert _export_with_scrubbing("api_key", []) == ()


@pytest.mark.parametrize(
    "key, value",
    [
        ("gen_ai.usage.prompt_tokens", (12, 340)),
        ("gen_ai.usage.prompt_tokens", ("12", "340")),
        ("http.response.header.x_ratelimit_remaining_tokens", ("1200",)),
        ("gen_ai.performance.time_to_first_token", (0.25, 1.5)),
        ("gen_ai.performance.time_to_first_token", ("0.25", "1.2e-05")),
        ("gen_ai.usage.prompt_tokens", (12, None, 340)),
        ("gen_ai.performance.time_to_first_token", (None, 0.25)),
    ],
)
def test_token_counts_and_timings_in_a_list_are_kept(key, value):
    assert _export_with_scrubbing(key, value) == value


def test_text_beside_token_counts_is_hidden():
    assert _export_with_scrubbing("max_tokens", ["12", "hunter2", "340"]) == ("12", HIDDEN, "340")


def test_missing_count_is_kept_beside_a_hidden_item():
    assert _export_with_scrubbing("max_tokens", [None, 4111111111111111, 5]) == (None, HIDDEN, "5")


@pytest.mark.parametrize("key", ["api_key", "access_tokens", "otp_tokens"])
def test_missing_item_is_hidden_under_a_secret_name(key):
    assert _export_with_scrubbing(key, ["hunter2", None]) == (HIDDEN, HIDDEN)


def test_kept_numbers_become_text_beside_a_hidden_one():
    """An OTel array holds one type, so ``[12, "[SCRUBBED]"]`` would not be a valid attribute."""
    assert _export_with_scrubbing("max_tokens", [12, 4111111111111111]) == ("12", HIDDEN)


@pytest.mark.parametrize(
    "key, value, expected",
    [
        ("tags", ("a", "b"), ("a", "b")),
        ("scores", (1, 2), (1, 2)),
        ("contacts", ("john@example.com", "safe"), (HIDDEN, "safe")),
        ("http.response.header.content_type", ("application/json",), ("application/json",)),
    ],
)
def test_lists_under_other_names_are_scrubbed_by_value_only(key, value, expected):
    assert _export_with_scrubbing(key, value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"auth": {"tokens": ["hunter2"], "max_tokens": [5]}}, {"auth": {"tokens": [HIDDEN], "max_tokens": [5]}}),
        ({"items": [{"api_key": ("hunter2",)}, "safe"]}, {"items": [{"api_key": (HIDDEN,)}, "safe"]}),
        ({"passwords": [["hunter2"], {"value": "hunter2"}, None]}, {"passwords": [[HIDDEN], HIDDEN, HIDDEN]}),
    ],
)
def test_nested_lists_under_a_secret_name_are_hidden(value, expected):
    assert ScrubbingSpanProcessor()._scrub_dict_value(value) == expected


@pytest.mark.parametrize("attribute", ["input", "output"])
@pytest.mark.parametrize(
    "value, expected",
    [
        ({"api_key": ["hunter2", 123456, True]}, {"api_key": [HIDDEN, HIDDEN, HIDDEN]}),
        ({"password": [["hunter2"], [["hunter2"]]]}, {"password": [[HIDDEN], [[HIDDEN]]]}),
        ({"api_key": [None, "hunter2"], "token": []}, {"api_key": [None, HIDDEN], "token": []}),
        # Objects are judged by their own keys.
        (
            {"credentials": [{"password": "hunter2", "user": "ann"}, "hunter2"]},
            {"credentials": [{"password": HIDDEN, "user": "ann"}, HIDDEN]},
        ),
        ({"api_key": ['{"user": "ann"}']}, {"api_key": [HIDDEN]}),
        (
            {"tags": ["a"], "max_tokens": [5], "authors": ["Tolkien"], "sort_key": ["date"]},
            {"tags": ["a"], "max_tokens": [5], "authors": ["Tolkien"], "sort_key": ["date"]},
        ),
    ],
)
def test_lists_under_secret_keys_inside_json_are_hidden(attribute, value, expected):
    messages = [{"role": "tool", "content": json.dumps(value)}, value]

    exported = json.loads(_export_with_scrubbing(attribute, json.dumps(messages)))

    assert [json.loads(exported[0]["content"]), exported[1]] == [expected, expected]


def test_list_nested_too_deep_inside_json_does_not_stop_scrubbing():
    nested = "[" * 200 + '"john@example.com"' + "]" * 200

    assert "john@example.com" not in _export_with_scrubbing("input", '{"api_key": ' + nested + "}")
