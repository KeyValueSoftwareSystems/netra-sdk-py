"""Token counts survive scrubbing; credentials do not."""

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.processors.scrubbing_span_processor import ScrubbingSpanProcessor


def _export_with_scrubbing(attributes):
    """Return the attributes the exporter receives for one span recorded with scrubbing on."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(ScrubbingSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    provider.get_tracer("test").start_span("llm", attributes=attributes).end()
    (span,) = exporter.get_finished_spans()
    return dict(span.attributes)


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
        ],
    )
    def test_numeric_count_is_exported_unchanged(self, key):
        assert _export_with_scrubbing({key: 1234}) == {key: 1234}

    @pytest.mark.parametrize(
        "key", ["gen_ai.performance.time_to_first_token", "gen_ai.performance.relative_time_to_first_token"]
    )
    def test_time_to_first_token_is_exported_unchanged(self, key):
        assert _export_with_scrubbing({key: 0.5123419761657715}) == {key: 0.5123419761657715}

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
        ],
    )
    @pytest.mark.parametrize("value", ["hunter2", "123456", 123456])
    def test_credential_name_is_scrubbed_even_when_the_value_is_numeric(self, key, value):
        assert _export_with_scrubbing({key: value}) == {key: "[SCRUBBED]"}
