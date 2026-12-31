"""Token counts survive scrubbing; credentials do not."""

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra import SpanWrapper, UsageModel
from netra.instrumentation.libraries.openai.utils import _set_custom_usage_attribute
from netra.instrumentation.span_utils import record_span_timing
from netra.processors.scrubbing_span_processor import ScrubbingSpanProcessor


def _provider_with_scrubbing():
    """Return a provider with scrubbing on, and the exporter that receives its spans."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ScrubbingSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _export_recorded(record):
    """Return the attributes the exporter receives for one span that ``record`` writes to."""
    provider, exporter = _provider_with_scrubbing()
    with provider.get_tracer("test").start_as_current_span("llm") as span:
        record(span)
    (exported,) = exporter.get_finished_spans()
    return dict(exported.attributes)


def _export_with_scrubbing(attributes):
    return _export_recorded(lambda span: span.set_attributes(attributes))


class TestTokenCountsAreKept:
    """Token counts and limits are not credentials, although their names contain ``token``."""

    @pytest.mark.parametrize(
        "key",
        [
            "gen_ai.usage.prompt_tokens",
            "gen_ai.usage.completion_tokens",
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.total_tokens",
            "llm.usage.total_tokens",
            "gen_ai.usage.reasoning_tokens",
            "gen_ai.usage.reasoning.output_tokens",
            "gen_ai.usage.cache_read_input_tokens",
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.cache_creation_input_tokens_30m",
            "gen_ai.usage.cache_creation_input_tokens_12h",
            "gen_ai.usage.details.input_audio_tokens",
            "gen_ai.usage.details.cached_content_token_count",
            "pydantic_ai.final_usage.request_tokens",
            "gen_ai.request.max_tokens",
            "gen_ai.request.max_completion_tokens",
            "llm.watsonx.min_new_tokens",
            "llm.watsonx.completions.tokens",
            "outputTokens",
            "inputTextTokenCount",
            "x-amzn-bedrock-input-token-count",
            "token_limit",
            "agent.token_budget",
            "llm.token_count.prompt",
            "llm.token_count.completion_details.reasoning",
        ],
    )
    def test_numeric_count_is_exported_unchanged(self, key):
        assert _export_with_scrubbing({key: 1234}) == {key: 1234}

    @pytest.mark.parametrize(
        "key", ["gen_ai.performance.time_to_first_token", "gen_ai.performance.relative_time_to_first_token"]
    )
    @pytest.mark.parametrize(
        "elapsed, recorded",
        [
            (0.02568221092224121, "0.02568221092224121"),
            (0.00010280609130859375, "0.00010280609130859375"),
            (1.2e-05, "1.2e-05"),
            (1e-05, "1e-05"),
            (0.0, "0.0"),
            (125.5, "125.5"),
        ],
    )
    def test_recorded_time_to_first_token_is_exported_unchanged(self, key, elapsed, recorded):
        exported = _export_recorded(
            lambda span: record_span_timing(
                span, key, event_time=elapsed, reference_time=0.0, record_event_timestamp=True
            )
        )

        # The backend does not read the timestamp, so it stays scrubbed.
        assert exported == {key: recorded, f"{key}.timestamp": "[SCRUBBED]"}

    @pytest.mark.parametrize(
        "value",
        ["123456", "482913.0", "4111111111111111", "0.5 hunter2", "hunter2", "1e999", "nan", "", 482913, -1.0, True],
    )
    def test_value_that_is_not_a_duration_is_scrubbed_under_a_timing_name(self, value):
        key = "gen_ai.performance.time_to_first_token"

        assert _export_with_scrubbing({key: value}) == {key: "[SCRUBBED]"}

    @pytest.mark.parametrize("value", ["0.0256", "1.2e-05"])
    def test_duration_text_is_scrubbed_under_a_count_name(self, value):
        key = "gen_ai.usage.prompt_tokens"

        assert _export_with_scrubbing({key: value}) == {key: "[SCRUBBED]"}

    @pytest.mark.parametrize("value", ["87", "87.0"])
    def test_count_recorded_as_a_digit_string_is_kept(self, value):
        """Deepgram usage is recorded with ``str(count)``."""
        key = "gen_ai.usage.summary.prompt_tokens"

        assert _export_with_scrubbing({key: value}) == {key: value}

    def test_counts_nested_in_a_dict_are_kept_and_credentials_beside_them_scrubbed(self):
        usage = {"input_tokens": 5, "access_token": "abc", "details": {"cached_tokens": 2, "password": 1234}}

        assert ScrubbingSpanProcessor()._scrub_dict_value(usage) == {
            "input_tokens": 5,
            "access_token": "[SCRUBBED]",
            "details": {"cached_tokens": 2, "password": "[SCRUBBED]"},
        }

    @pytest.mark.parametrize("key", ["netra.usage", "input", "output"])
    def test_counts_inside_a_json_string_attribute_are_kept(self, key):
        value = json.dumps([{"usage_type": "input_tokens", "max_tokens": 256, "usage": {"total_tokens": 42}}])

        assert _export_with_scrubbing({key: value}) == {key: value}

    @pytest.mark.parametrize(
        "value",
        [
            "hunter2",
            "ghp_abcdefghij",
            "12ab",
            "87 hunter2",
            "87\n",
            "",
            True,
            # As long as a card number.
            4111111111111111,
            "4111111111111111",
            float("nan"),
        ],
    )
    def test_value_that_is_not_a_count_is_scrubbed_under_a_count_name(self, value):
        key = "gen_ai.usage.prompt_tokens"

        assert _export_with_scrubbing({key: value}) == {key: "[SCRUBBED]"}

    @pytest.mark.parametrize(
        "key",
        [
            "token",
            "access_token",
            "refresh_token",
            "id_token",
            "github_token",
            "session_token",
            "accessToken",
            "x-auth-token",
            "api_key",
            "password",
            "access_tokens",
            "refreshTokens",
            "api.tokens",
            "id_token_count",
            "accesstokens",
            "secret_tokens",
            "bearer_tokens",
            "prompt_tokens_password",
            "prompt_tokens.api_key",
            "input_tokens.github_token",
            "tokens.github",
            "access_token_limit",
            "token_budget_password",
            "llm.token_count.github_token",
            "llm.token_count.prompt_details.api_key",
            "otp_tokens",
            "mfaTokens",
            "pin_tokens",
            "one_time_tokens",
            "verification_tokens",
            "reset_tokens",
            "csrf_tokens",
            "jwt_tokens",
            "device_tokens",
            "bot_tokens",
            "github_tokens",
            "slack_tokens",
            "otp_token_count",
            "github_token.tokens",
        ],
    )
    @pytest.mark.parametrize("value", ["hunter2", "123456", 123456])
    def test_credential_name_is_scrubbed_even_when_the_value_is_numeric(self, key, value):
        assert _export_with_scrubbing({key: value}) == {key: "[SCRUBBED]"}


def _reject_constant(name):
    raise ValueError(f"{name} is not valid JSON")


def _parse_strictly(usage_json):
    """Parse as strictly as the backend's ``JSON.parse``, which refuses ``NaN``."""
    return json.loads(usage_json, parse_constant=_reject_constant)


def _export_usage(usage_json):
    return _parse_strictly(_export_with_scrubbing({"netra.usage": usage_json})["netra.usage"])


class TestUsageStaysReadable:
    """The backend drops every ``netra.usage`` entry when the attribute is not a valid JSON list of objects."""

    @pytest.mark.parametrize("cost", [0.00011416666666666667, 0.0123456789, 0.001234567, 1e-05, 0.0, 1234567890.12])
    @pytest.mark.parametrize("units", [0, 42, 123456789, 4155551234, 4111111111111111])
    def test_cost_and_units_from_set_usage_are_exported_unchanged(self, monkeypatch, cost, units):
        provider, exporter = _provider_with_scrubbing()
        monkeypatch.setattr("netra.span_wrapper.trace.get_tracer", provider.get_tracer)

        with SpanWrapper("call") as span:
            span.set_usage([UsageModel(model="m", usage_type="api", units_used=units, cost_in_usd=cost)])

        (exported,) = exporter.get_finished_spans()
        assert _parse_strictly(exported.attributes["netra.usage"]) == [
            {"model": "m", "usage_type": "api", "units_used": units, "cost_in_usd": cost}
        ]

    def test_provider_reported_cost_is_exported_unchanged(self):
        usage = {"cost": 0.00011416666666666667}

        exported = _export_recorded(lambda span: _set_custom_usage_attribute(span, usage, "m"))

        assert _parse_strictly(exported["netra.usage"]) == [
            {"model": "m", "usage_type": "total", "cost_in_usd": 0.00011416666666666667}
        ]

    def test_other_fields_are_scrubbed_and_numbers_beside_them_kept(self):
        usage = [
            {
                "model": "mail john@example.com",
                "usage_type": "api",
                "units_used": 4155551234,
                "cost_in_usd": 0.0123456789,
                "phone": 4155551234,
                "api_key": "hunter2",
                "details": {"units_used": 4155551234},
            },
            {"model": "", "usage_type": "tokens", "units_used": None, "cost_in_usd": 1e-05},
        ]

        assert _export_usage(json.dumps(usage)) == [
            {
                "model": "mail [SCRUBBED]",
                "usage_type": "api",
                "units_used": 4155551234,
                "cost_in_usd": 0.0123456789,
                "phone": "[SCRUBBED]",
                "api_key": "[SCRUBBED]",
                "details": {"units_used": "[SCRUBBED]"},
            },
            {"model": "", "usage_type": "tokens", "units_used": None, "cost_in_usd": 1e-05},
        ]

    @pytest.mark.parametrize("field", ["cost_in_usd", "units_used"])
    @pytest.mark.parametrize("secret", ["sk-1234567890abcdef1234", "4111111111111111", "password=hunter2"])
    def test_secret_string_in_a_number_field_is_scrubbed(self, field, secret):
        assert _export_usage(json.dumps([{"usage_type": "api", field: secret}])) == [
            {"usage_type": "api", field: "[SCRUBBED]"}
        ]

    @pytest.mark.parametrize("number", ["NaN", "-Infinity", "1e999"])
    def test_non_finite_number_does_not_break_the_other_entries(self, number):
        usage = f'[{{"usage_type": "a", "cost_in_usd": {number}}}, {{"usage_type": "b", "cost_in_usd": 0.0123456789}}]'

        assert _export_usage(usage) == [
            {"usage_type": "a", "cost_in_usd": "[SCRUBBED]"},
            {"usage_type": "b", "cost_in_usd": 0.0123456789},
        ]

    def test_value_hidden_by_a_repeated_key_is_not_exported(self):
        exported = _export_with_scrubbing({"netra.usage": '[{"usage_type": "john@example.com", "usage_type": "api"}]'})

        assert exported == {"netra.usage": '[{"usage_type": "api"}]'}

    def test_malformed_json_is_scrubbed_as_text(self):
        usage = '[{"model": "john@example.com", "cost_in_usd": 0.5'

        assert _export_with_scrubbing({"netra.usage": usage}) == {
            "netra.usage": '[{"model": "[SCRUBBED]", "cost_in_usd": 0.5'
        }

    @pytest.mark.parametrize("depth", [200, 200_000])
    def test_json_too_deep_to_walk_is_replaced_by_valid_json(self, depth):
        assert _export_usage("[" * depth + "]" * depth) == "[SCRUBBED]"
