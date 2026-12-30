"""
Unit tests for CohereInstrumentor class.
Minimal tests focusing on core functionality and happy path scenarios.
"""

import json
from types import SimpleNamespace
from typing import Collection
from unittest.mock import Mock, patch

import pytest
from opentelemetry.semconv_ai import LLMRequestTypeValues
from packaging.requirements import Requirement

from netra.instrumentation.libraries.cohere import (
    CohereInstrumentor,
    _llm_request_type_by_method,
    _set_input_attributes,
    _set_response_attributes,
    should_send_prompts,
)


class TestCohereInstrumentor:
    """Test CohereInstrumentor core functionality."""

    def test_initialization(self):
        """Test CohereInstrumentor initialization."""
        # Act
        instrumentor = CohereInstrumentor()

        # Assert
        assert instrumentor is not None
        assert hasattr(instrumentor, "_instrument")
        assert hasattr(instrumentor, "_uninstrument")
        assert hasattr(instrumentor, "instrumentation_dependencies")

    def test_initialization_with_exception_logger(self):
        """Test CohereInstrumentor initialization with custom exception logger."""
        # Arrange
        mock_logger = Mock()

        # Act
        instrumentor = CohereInstrumentor(exception_logger=mock_logger)

        # Assert
        assert instrumentor is not None

    def test_instrumentation_dependencies(self):
        """Test instrumentation_dependencies returns correct packages."""
        # Arrange
        instrumentor = CohereInstrumentor()

        # Act
        dependencies = instrumentor.instrumentation_dependencies()

        # Assert
        assert isinstance(dependencies, Collection)
        assert "cohere >=5.8.0, <8" in dependencies

    @pytest.mark.parametrize(
        "version,is_supported", [("4.3.0", False), ("5.6.2", False), ("5.8.0", True), ("7.4.0", True), ("8.0.0", False)]
    )
    def test_only_versions_with_the_v2_client_are_supported(self, version: str, is_supported: bool) -> None:
        """An older version gives a message with its version, instead of an ``AttributeError``."""
        (dependency,) = CohereInstrumentor().instrumentation_dependencies()

        assert Requirement(dependency).specifier.contains(version) is is_supported

    @patch("netra.instrumentation.libraries.cohere.get_tracer")
    @patch("netra.instrumentation.libraries.cohere.wrap_function_wrapper")
    def test_instrument_with_default_parameters(self, mock_wrap_function, mock_get_tracer):
        """Test _instrument method with default parameters."""
        # Arrange
        instrumentor = CohereInstrumentor()
        mock_tracer = Mock()
        mock_get_tracer.return_value = mock_tracer

        # Act
        instrumentor._instrument()

        # Assert
        mock_get_tracer.assert_called_once()
        # Should wrap all methods defined in WRAPPED_METHODS (6 methods)
        assert mock_wrap_function.call_count == 6

    @patch("netra.instrumentation.libraries.cohere.get_tracer")
    @patch("netra.instrumentation.libraries.cohere.wrap_function_wrapper")
    def test_instrument_with_custom_tracer_provider(self, mock_wrap_function, mock_get_tracer):
        """Test _instrument method with custom tracer provider."""
        # Arrange
        instrumentor = CohereInstrumentor()
        mock_tracer_provider = Mock()
        mock_tracer = Mock()
        mock_get_tracer.return_value = mock_tracer

        # Act
        instrumentor._instrument(tracer_provider=mock_tracer_provider)

        # Assert
        mock_get_tracer.assert_called_once_with(
            "netra.instrumentation.cohere", mock_get_tracer.call_args[0][1], mock_tracer_provider  # version
        )
        assert mock_wrap_function.call_count == 6

    @patch("netra.instrumentation.libraries.cohere.unwrap")
    def test_uninstrument(self, mock_unwrap):
        """Test _uninstrument method unwraps all wrapped methods."""
        # Arrange
        instrumentor = CohereInstrumentor()

        # Act
        instrumentor._uninstrument()

        # Assert
        # Should unwrap all methods defined in WRAPPED_METHODS (6 methods)
        assert mock_unwrap.call_count == 6


class TestUtilityFunctions:
    """Test utility functions in the cohere instrumentation module."""

    @patch.dict("os.environ", {"TRACELOOP_TRACE_CONTENT": "true"})
    def test_should_send_prompts_true_from_env(self):
        """Test should_send_prompts returns True when environment variable is set."""
        # Act
        result = should_send_prompts()

        # Assert
        assert result is True

    def test_should_send_prompts_default(self):
        """Test should_send_prompts returns default value when no environment variable is set."""
        # Act
        result = should_send_prompts()

        # Assert
        assert result is True  # Default behavior when no env var is set

    def test_llm_request_type_by_method(self):
        """Test _llm_request_type_by_method returns correct request types."""
        # Arrange & Act & Assert
        from opentelemetry.semconv_ai import LLMRequestTypeValues

        test_cases = [
            ("chat", LLMRequestTypeValues.CHAT),
            ("chat_stream", LLMRequestTypeValues.CHAT),
            ("rerank", LLMRequestTypeValues.RERANK),
            ("unknown_method", LLMRequestTypeValues.UNKNOWN),
            (None, LLMRequestTypeValues.UNKNOWN),
        ]

        for method, expected_type in test_cases:
            result = _llm_request_type_by_method(method)
            assert result == expected_type


class TestSpanIO:
    """Test structured ``input``/``output`` built from Cohere requests and responses."""

    @staticmethod
    def _span():
        span = Mock()
        span.attributes = {}
        span.set_attribute.side_effect = span.attributes.__setitem__
        return span

    def test_chat_messages_become_input_entries(self):
        """Chat message dicts keep their role and content."""
        span = self._span()
        messages = [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}]

        _set_input_attributes(span, LLMRequestTypeValues.CHAT, {"messages": messages})

        assert json.loads(span.attributes["input"]) == messages

    def test_chat_response_content_items_join_into_one_assistant_entry(self):
        """Text items of a chat response's content list join into one assistant entry."""
        span = self._span()
        content = [SimpleNamespace(type="text", text="Hello"), SimpleNamespace(type="text", text="world")]
        response = SimpleNamespace(id="r1", message=SimpleNamespace(content=content), usage=None)

        _set_response_attributes(span, LLMRequestTypeValues.CHAT, response)

        assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Hello\nworld"}]

    def test_chat_list_content_is_json_with_inline_data_replaced(self):
        """Content-part lists become JSON text with base64 images replaced; None content stays null."""
        span = self._span()
        parts = [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        ]
        messages = [{"role": "user", "content": parts}, SimpleNamespace(content=None)]

        _set_input_attributes(span, LLMRequestTypeValues.CHAT, {"messages": messages})

        user, typed = json.loads(span.attributes["input"])
        assert json.loads(user["content"]) == [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "[image]"}},
        ]
        assert typed == {"role": "user", "content": None}

    def test_rerank_documents_and_results(self):
        """Rerank documents and query become input entries and results become output entries."""
        span = self._span()
        response = SimpleNamespace(
            id="r1", results=[SimpleNamespace(index=1, relevance_score=0.9, document=SimpleNamespace(text="doc b"))]
        )

        _set_input_attributes(span, LLMRequestTypeValues.RERANK, {"documents": ["doc a", "doc b"], "query": "q"})
        _set_response_attributes(span, LLMRequestTypeValues.RERANK, response)

        assert json.loads(span.attributes["input"]) == [
            {"role": "system", "content": "doc a"},
            {"role": "system", "content": "doc b"},
            {"role": "user", "content": "q"},
        ]
        assert json.loads(span.attributes["output"]) == [{"role": "assistant", "content": "Doc 1, Score: 0.9\ndoc b"}]
