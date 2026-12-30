"""
Unit tests for ScrubbingSpanProcessor class.
Tests scrubbing functionality for sensitive data patterns and edge cases.
"""

import json
import time
from unittest.mock import Mock, patch

import pytest

from netra.processors.scrubbing_span_processor import ScrubbingSpanProcessor


class TestScrubbingSpanProcessor:
    """Test ScrubbingSpanProcessor core functionality."""

    def test_initialization(self):
        """Test ScrubbingSpanProcessor initialization."""
        # Act
        processor = ScrubbingSpanProcessor()

        # Assert
        assert processor is not None
        assert hasattr(processor, "on_start")
        assert hasattr(processor, "on_end")
        assert hasattr(processor, "force_flush")
        assert hasattr(processor, "shutdown")
        assert processor.scrub_replacement == "[SCRUBBED]"

    def test_on_start_method(self):
        """Test on_start method (no-op implementation)."""
        # Arrange
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()
        mock_parent_context = Mock()

        # Act & Assert (should not raise any exception)
        processor.on_start(mock_span, mock_parent_context)

    def test_on_end_scrubs_sensitive_attributes(self):
        """Test on_end method scrubs sensitive data from span attributes."""
        # Arrange
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()

        # Mock span attributes with sensitive data
        mock_span._attributes = {
            "user_email": "john.doe@example.com",
            "api_key": "sk-1234567890abcdef1234567890abcdef",
            "password": "supersecret123",
            "normal_data": "This is normal data",
            "phone": "+1-555-123-4567",
            "credit_card": "4111111111111111",
        }

        # Act
        processor.on_end(mock_span)

        # Assert
        expected_scrubbed = {
            "user_email": "[SCRUBBED]",
            "api_key": "[SCRUBBED]",
            "password": "[SCRUBBED]",
            "normal_data": "This is normal data",
            "phone": "[SCRUBBED]",
            "credit_card": "[SCRUBBED]",
        }
        assert mock_span._attributes == expected_scrubbed

    def test_on_end_handles_missing_attributes(self):
        """Test on_end method handles spans without _attributes gracefully."""
        # Arrange
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()
        mock_span._attributes = None

        # Act & Assert (should not raise any exception)
        processor.on_end(mock_span)

    @patch("netra.processors.scrubbing_span_processor.logger")
    def test_on_end_handles_exceptions(self, mock_logger):
        """Test on_end method handles exceptions gracefully."""
        # Arrange
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()

        # Configure mock to raise exception when accessing _attributes
        mock_span._attributes = {"test": "value"}
        # Make the items() method raise an exception
        mock_span._attributes = Mock()
        mock_span._attributes.items.side_effect = Exception("Test exception")

        # Act
        processor.on_end(mock_span)

        # Assert
        mock_logger.exception.assert_called_once()
        assert "Error scrubbing span attributes:" in str(mock_logger.exception.call_args)

    def test_is_sensitive_key(self):
        """Test _is_sensitive_key method identifies sensitive keys correctly."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test sensitive keys
        sensitive_keys = [
            "password",
            "passwd",
            "pwd",
            "secret",
            "token",
            "api_key",
            "auth",
            "authorization",
            "bearer",
            "credential",
            "private_key",
            "access_token",
            "refresh_token",
            "session_token",
            "x-api-key",
            "x-auth-token",
            "cookie",
            "set-cookie",
        ]

        for key in sensitive_keys:
            assert processor._is_sensitive_key(key) is True
            assert processor._is_sensitive_key(key.upper()) is True
            assert processor._is_sensitive_key(f"user_{key}") is True

        # Test non-sensitive keys
        non_sensitive_keys = ["username", "email", "name", "id", "data", "response"]
        for key in non_sensitive_keys:
            assert processor._is_sensitive_key(key) is False

    def test_scrub_string_value_email_pattern(self):
        """Test _scrub_string_value method scrubs email patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("Contact us at john.doe@example.com", "Contact us at [SCRUBBED]"),
            ("Email: user@domain.co.uk", "Email: [SCRUBBED]"),
            ("Multiple emails: a@b.com and c@d.org", "Multiple emails: [SCRUBBED] and [SCRUBBED]"),
            ("No email here", "No email here"),
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_string_value_phone_pattern(self):
        """Test _scrub_string_value method scrubs phone patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("Call me at +1-555-123-4567", "Call me at [SCRUBBED]"),
            ("Phone: (555) 123-4567", "Phone: [SCRUBBED]"),
            ("Contact: 555.123.4567", "Contact: [SCRUBBED]"),
            ("No phone number", "No phone number"),
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_string_value_credit_card_pattern(self):
        """Test _scrub_string_value method scrubs credit card patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("Card: 4111111111111111", "Card: [SCRUBBED]"),
            ("Visa: 4000000000000002", "Visa: [SCRUBBED]"),
            ("MasterCard: 5555555555554444", "MasterCard: [SCRUBBED]"),
            ("Not a card: 123", "Not a card: 123"),
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_string_value_api_key_pattern(self):
        """Test _scrub_string_value method scrubs API key patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("API Key: sk-1234567890abcdef1234567890abcdef", "API Key: [SCRUBBED]"),
            ("Token: abcdef1234567890abcdef1234567890abcdef12", "[SCRUBBED]"),
            ("Short key: abc123", "Short key: abc123"),  # Too short to be considered API key
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_string_value_password_pattern(self):
        """Test _scrub_string_value method scrubs password patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("password: mysecretpass", "[SCRUBBED]"),
            ("Password=supersecret123", "[SCRUBBED]"),
            ("token: abc123def", "[SCRUBBED]"),
            ("username: john", "username: john"),  # Not a password pattern
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_string_value_bearer_token_pattern(self):
        """Test _scrub_string_value method scrubs Bearer token patterns."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            ("Authorization: Bearer abc123def456", "[SCRUBBED]"),
            ("Bearer token123", "[SCRUBBED]"),
        ]

        for input_str, expected in test_cases:
            result = processor._scrub_string_value(input_str)
            assert result == expected

    def test_scrub_dict_value(self):
        """Test _scrub_dict_value method scrubs nested dictionaries."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test case
        input_dict = {
            "user_email": "john@example.com",
            "api_key": "sk-1234567890abcdef1234567890abcdef",
            "normal_data": "safe data",
            "nested": {"password": "secret123", "username": "john_doe"},
        }

        expected = {
            "user_email": "[SCRUBBED]",
            "api_key": "[SCRUBBED]",
            "normal_data": "safe data",
            "nested": {"password": "[SCRUBBED]", "username": "john_doe"},
        }

        # Act
        result = processor._scrub_dict_value(input_dict)

        # Assert
        assert result == expected

    def test_scrub_list_value(self):
        """Test _scrub_list_value method scrubs lists and tuples."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test list
        input_list = ["john@example.com", "normal data", {"api_key": "secret123"}, ["nested@email.com", "safe"]]

        expected_list = ["[SCRUBBED]", "normal data", {"api_key": "[SCRUBBED]"}, ["[SCRUBBED]", "safe"]]

        result = processor._scrub_list_value(input_list)
        assert result == expected_list

        # Test tuple
        input_tuple = ("user@domain.com", "safe data")
        expected_tuple = ("[SCRUBBED]", "safe data")

        result = processor._scrub_list_value(input_tuple)
        assert result == expected_tuple
        assert isinstance(result, tuple)

    def test_scrub_key_value_comprehensive(self):
        """Test _scrub_key_value method with various data types."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Test cases
        test_cases = [
            # Sensitive key
            ("password", "any_value", ("password", "[SCRUBBED]")),
            # String value with email
            ("data", "Contact: user@example.com", ("data", "Contact: [SCRUBBED]")),
            # Dictionary value
            ("config", {"api_key": "secret"}, ("config", {"api_key": "[SCRUBBED]"})),
            # List value
            ("emails", ["user@domain.com", "safe"], ("emails", ["[SCRUBBED]", "safe"])),
            # Normal data
            ("username", "john_doe", ("username", "john_doe")),
            # Non-string value
            ("count", 42, ("count", 42)),
        ]

        for key, value, expected in test_cases:
            result = processor._scrub_key_value(key, value)
            assert result == expected

    def test_force_flush_method(self):
        """Test force_flush method (no-op implementation)."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Act & Assert (should not raise any exception)
        processor.force_flush()
        processor.force_flush(timeout_millis=5000)

    def test_shutdown_method(self):
        """Test shutdown method (no-op implementation)."""
        # Arrange
        processor = ScrubbingSpanProcessor()

        # Act & Assert (should not raise any exception)
        processor.shutdown()

    def test_complex_nested_data_scrubbing(self):
        """Test scrubbing of complex nested data structures."""
        # Arrange
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()

        # Complex nested structure with sensitive data
        mock_span._attributes = {
            "request_data": {
                "user": {
                    "email": "user@example.com",
                    "profile": {"phone": "555-123-4567", "preferences": ["email_notifications", "sms_alerts"]},
                },
                "auth": {"api_key": "sk-abcdef1234567890", "tokens": ["token1", "token2"]},
            },
            "response_list": [
                {"email": "admin@company.com", "role": "admin"},
                {"email": "user@company.com", "role": "user"},
            ],
            "normal_field": "This should not be scrubbed",
        }

        # Act
        processor.on_end(mock_span)

        # Assert
        result = mock_span._attributes

        # Check nested email scrubbing
        assert result["request_data"]["user"]["email"] == "[SCRUBBED]"
        assert result["request_data"]["user"]["profile"]["phone"] == "[SCRUBBED]"

        # Check sensitive key scrubbing
        assert result["request_data"]["auth"]["api_key"] == "[SCRUBBED]"

        # Check list scrubbing
        assert result["response_list"][0]["email"] == "[SCRUBBED]"
        assert result["response_list"][1]["email"] == "[SCRUBBED]"

        # Check normal data is preserved
        assert result["normal_field"] == "This should not be scrubbed"
        assert result["request_data"]["user"]["profile"]["preferences"] == ["email_notifications", "sms_alerts"]
        assert result["response_list"][0]["role"] == "admin"

    def test_input_output_message_lists_stay_valid_json(self):
        """Scrubbing a message list must not consume the JSON around a matched value."""
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()
        mock_span._attributes = {
            "input": json.dumps([{"role": "user", "content": "my password: hunter2"}]),
            "output": json.dumps([{"role": "assistant", "content": "Authorization: abc123"}]),
        }

        processor.on_end(mock_span)

        assert json.loads(mock_span._attributes["input"]) == [{"role": "user", "content": "my [SCRUBBED]"}]
        assert json.loads(mock_span._attributes["output"]) == [{"role": "assistant", "content": "[SCRUBBED]"}]

    def test_input_output_plain_text_and_clean_json_kept(self):
        """Non-JSON input is scrubbed as text; JSON with nothing to scrub is left byte for byte."""
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()
        clean = '[{"role":"user","content":"hi"}]'
        mock_span._attributes = {"input": "password: hunter2", "output": clean}

        processor.on_end(mock_span)

        assert mock_span._attributes["input"] == "[SCRUBBED]"
        assert mock_span._attributes["output"] == clean

    def test_input_json_keys_do_not_trigger_key_scrubbing(self):
        """Ordinary keys inside JSON input keep their values, even when they contain a sensitive word."""
        processor = ScrubbingSpanProcessor()
        mock_span = Mock()
        mock_span._attributes = {
            "input": json.dumps(
                {"token_count": 5, "monkey": "banana", "author": "Zoë", "contact": "user@company.com"},
                ensure_ascii=False,
            ),
            "output": json.dumps({"card": 4111111111111111, "max_tokens": 256}),
        }

        processor.on_end(mock_span)

        assert json.loads(mock_span._attributes["input"]) == {
            "token_count": 5,
            "monkey": "banana",
            "author": "Zoë",
            "contact": "[SCRUBBED]",
        }
        assert "Zoë" in mock_span._attributes["input"]
        assert json.loads(mock_span._attributes["output"]) == {"card": "[SCRUBBED]", "max_tokens": 256}

    def test_credential_keys_inside_tool_call_arguments_are_scrubbed(self):
        """Tool-call arguments are JSON inside the content string; credential keys there are scrubbed."""
        processor = ScrubbingSpanProcessor()
        content = json.dumps({"name": "login", "arguments": json.dumps({"user": "jane", "password": "hunter2"})})
        span = Mock()
        span._attributes = {"output": json.dumps([{"role": "assistant", "content": content, "tool_call_id": "c1"}])}

        processor.on_end(span)

        (entry,) = json.loads(span._attributes["output"])
        assert entry["tool_call_id"] == "c1"
        assert json.loads(json.loads(entry["content"])["arguments"]) == {"user": "jane", "password": "[SCRUBBED]"}

    def test_json_inside_a_string_stays_valid_when_a_pattern_is_scrubbed(self):
        """A pattern match inside nested JSON is scrubbed value by value, so it can't swallow the JSON around it."""
        processor = ScrubbingSpanProcessor()
        content = json.dumps({"q": "my password: hunter2", "k": 1})
        span = Mock()
        span._attributes = {"input": json.dumps([{"role": "tool", "content": content}])}

        processor.on_end(span)

        (entry,) = json.loads(span._attributes["input"])
        assert json.loads(entry["content"]) == {"q": "my [SCRUBBED]", "k": 1}

    def test_credential_keys_inside_json_match_by_whole_word(self):
        """Credential keys are matched by whole word, so ordinary argument names keep their values."""
        processor = ScrubbingSpanProcessor()
        args = {
            "dbPassword": "p1",
            "x-api-key": "k1",
            "access_token": "t1",
            "clientSecret": "s1",
            "auth": "a1",
            "author": "Tolkien",
            "keyword": "rings",
            "sort_key": "date",
            "max_tokens": 100,
            "timespan": "1d",
            "token": None,
        }
        span = Mock()
        span._attributes = {"output": json.dumps([{"role": "tool", "content": json.dumps(args)}])}

        processor.on_end(span)

        assert json.loads(json.loads(span._attributes["output"])[0]["content"]) == {
            "dbPassword": "[SCRUBBED]",
            "x-api-key": "[SCRUBBED]",
            "access_token": "[SCRUBBED]",
            "clientSecret": "[SCRUBBED]",
            "auth": "[SCRUBBED]",
            "author": "Tolkien",
            "keyword": "rings",
            "sort_key": "date",
            "max_tokens": 100,
            "timespan": "1d",
            "token": None,
        }

    def test_text_that_only_starts_like_json_is_scrubbed_as_text(self):
        """A nested string that starts with a bracket but isn't JSON is scrubbed as plain text."""
        processor = ScrubbingSpanProcessor()

        scrubbed = processor._scrub_json_string(
            json.dumps([{"role": "user", "content": "[note] mail bob@example.com"}])
        )

        assert json.loads(scrubbed) == [{"role": "user", "content": "[note] mail [SCRUBBED]"}]

    def test_json_keys_with_sensitive_patterns_are_scrubbed(self):
        """Keys inside JSON input/output are user data and are scrubbed for patterns like values."""
        processor = ScrubbingSpanProcessor()

        assert processor._scrub_json_string('{"alice@example.com": 3}') == '{"[SCRUBBED]": 3}'

    def test_json_keys_that_scrub_to_the_same_value_keep_every_value(self):
        processor = ScrubbingSpanProcessor()

        scrubbed = json.loads(processor._scrub_json_string('{"a@example.com": 1, "b@example.com": 2}'))

        assert scrubbed == {"[SCRUBBED]": 1, "[SCRUBBED]_1": 2}

    def test_deeply_nested_json_is_scrubbed_as_text(self):
        """JSON too deep to walk falls back to scrubbing the text, and the rest of the span is still scrubbed."""
        processor = ScrubbingSpanProcessor()
        span = Mock()
        span._attributes = {"output": "[" * 2_000 + '"bob@example.com"' + "]" * 2_000, "note": "call bob@example.com"}

        processor.on_end(span)

        assert "bob@example.com" not in span._attributes["output"]
        assert span._attributes["note"] == "call [SCRUBBED]"

    def test_an_attribute_that_fails_to_scrub_is_replaced_and_the_rest_still_scrubbed(self):
        processor = ScrubbingSpanProcessor()
        span = Mock()
        span._attributes = {"input": "boom", "note": "mail bob@example.com"}
        original = processor._scrub_key_value

        def failing(key, value):
            if key == "input":
                raise RuntimeError("scrub failed")
            return original(key, value)

        with patch.object(processor, "_scrub_key_value", side_effect=failing):
            processor.on_end(span)

        assert span._attributes == {"input": "[SCRUBBED]", "note": "mail [SCRUBBED]"}


class TestEmailPatternIsLinearTime:
    """Regression tests for audit finding H-9 (email regex ReDoS)."""

    # The default attribute length limit; the old pattern took ~20 s per attribute this long.
    LENGTH = 50_000

    @pytest.mark.parametrize(
        "adversarial",
        [
            "a." * (LENGTH // 2),
            "a." * (LENGTH // 2) + "@",
            "a@" + "a." * (LENGTH // 2),
            "a@a." * (LENGTH // 4),
        ],
        ids=["dotted-run", "dotted-run-then-at", "at-then-dotted-run", "repeated-addresses"],
    )
    def test_adversarial_input_is_scrubbed_quickly(self, adversarial):
        processor = ScrubbingSpanProcessor()

        start = time.perf_counter()
        processor._scrub_string_value(adversarial)
        elapsed = time.perf_counter() - start

        assert elapsed < 0.1, f"scrubbing took {elapsed:.2f}s"

    @pytest.mark.parametrize(
        "email",
        [
            "john.doe@example.com",
            "a+tag@sub.domain.co.uk",
            "UPPER@EXAMPLE.ORG",
            "x_y%z@host-name.io",
            "n" * 70 + "@example.com",
            "a@" + "d" * 70 + ".com",
        ],
    )
    def test_still_scrubs_ordinary_emails(self, email):
        processor = ScrubbingSpanProcessor()

        assert processor._scrub_string_value(f"contact {email} today") == "contact [SCRUBBED] today"

    def test_pipe_is_not_part_of_the_top_level_domain(self):
        """The old ``[A-Z|a-z]`` class matched a literal ``|`` in the TLD."""
        processor = ScrubbingSpanProcessor()

        assert processor._scrub_string_value("user@example.c|m") == "user@example.c|m"
