"""Tests for SpanIOProcessor folding legacy indexed gen_ai message keys into input/output.

The folded messages are written when the span ends, by replacing the attributes of the span that the
processors and the exporter receive, so the tests read the exported span.
"""

import gc
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from opentelemetry.sdk.trace import ReadableSpan, Span, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from netra.instrumentation import message_builder
from netra.instrumentation.message_builder import build_messages, tool_call_entry
from netra.processors import span_io_processor
from netra.processors.instrumentation_span_processor import InstrumentationSpanProcessor
from netra.processors.span_io_processor import SpanIOProcessor


class _CollectingExporter(SpanExporter):  # type: ignore[misc]
    def __init__(self) -> None:
        self.spans: List[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


def _start_span(attributes: Optional[Dict[str, Any]] = None) -> Tuple[Span, _CollectingExporter]:
    # Same processor order as the Tracer setup: InstrumentationSpanProcessor first, the exporting processor last.
    provider = TracerProvider()
    provider.add_span_processor(InstrumentationSpanProcessor())
    provider.add_span_processor(SpanIOProcessor())
    exporter = _CollectingExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test").start_span("third_party.chat", attributes=attributes), exporter


def _end(span: Span, exporter: _CollectingExporter) -> Dict[str, Any]:
    span.end()
    (exported,) = exporter.spans
    return dict(exported.attributes or {})


def test_indexed_keys_are_folded_into_input_and_output_and_not_stored():
    span, exporter = _start_span()
    span.set_attribute("gen_ai.prompt.0.role", "user")
    span.set_attribute("gen_ai.prompt.0.content", "hi")
    span.set_attributes({"gen_ai.completion.0.role": "assistant", "gen_ai.completion.0.content": "hello"})
    span.set_attribute("gen_ai.completion.0.finish_reason", "stop")

    attrs = _end(span, exporter)
    assert json.loads(attrs["input"]) == [{"role": "user", "content": "hi"}]
    assert json.loads(attrs["output"]) == [{"role": "assistant", "content": "hello", "finish_reason": "stop"}]
    assert not any(key.startswith(("gen_ai.prompt", "gen_ai.completion")) for key in attrs)


def test_messages_are_built_once_when_the_span_ends(monkeypatch):
    calls = []
    build = span_io_processor._build_messages
    monkeypatch.setattr(span_io_processor, "_build_messages", lambda index_map: calls.append(1) or build(index_map))
    span, exporter = _start_span()
    for index in range(20):
        span.set_attributes({f"gen_ai.prompt.{index}.role": "user", f"gen_ai.prompt.{index}.content": f"m{index}"})

    assert span.attributes["input"] == ""
    attrs = _end(span, exporter)

    assert len(calls) == 1
    assert len(json.loads(attrs["input"])) == 20


def test_plural_indexed_keys_are_folded_in_index_order():
    span, exporter = _start_span()
    span.set_attribute("gen_ai.prompts.1.content", "second")
    span.set_attribute("gen_ai.prompts.0.content", "first")

    attrs = _end(span, exporter)
    assert [entry["content"] for entry in json.loads(attrs["input"])] == ["first", "second"]


def test_indexed_keys_do_not_overwrite_input_already_written():
    span, exporter = _start_span()
    span.set_attribute("input", "already")
    span.set_attribute("gen_ai.prompt.0.content", "hi")

    attrs = _end(span, exporter)
    assert attrs["input"] == "already"
    assert "gen_ai.prompt.0.content" not in attrs


def test_input_written_after_indexed_keys_wins():
    span, exporter = _start_span()
    span.set_attribute("gen_ai.prompt.0.content", "hi")
    span.set_attribute("input", "explicit")

    assert _end(span, exporter)["input"] == "explicit"


def test_non_message_gen_ai_keys_pass_through():
    span, exporter = _start_span()
    span.set_attribute("gen_ai.request.model", "gpt-4")

    assert span.attributes["gen_ai.request.model"] == "gpt-4"
    assert _end(span, exporter)["gen_ai.request.model"] == "gpt-4"


def test_messages_are_ordered_by_index_and_missing_indexes_skipped():
    span, exporter = _start_span()
    span.set_attribute("gen_ai.prompt.10.content", "last")
    span.set_attribute("gen_ai.prompt.0.content", "first")
    span.set_attribute("gen_ai.prompt.2.content", "middle")

    attrs = _end(span, exporter)
    assert json.loads(attrs["input"]) == [{"content": "first"}, {"content": "middle"}, {"content": "last"}]


def test_indexed_keys_passed_at_span_creation_are_folded():
    span, exporter = _start_span(
        {"gen_ai.prompt.0.role": "user", "gen_ai.prompt.0.content": "hi", "gen_ai.request.model": "gpt-4"}
    )

    attrs = _end(span, exporter)
    assert json.loads(attrs["input"]) == [{"role": "user", "content": "hi"}]
    assert attrs["gen_ai.request.model"] == "gpt-4"
    assert not any(key.startswith("gen_ai.prompt") for key in attrs)


def test_folded_tool_call_fields_become_tool_call_entries():
    span, exporter = _start_span()
    span.set_attributes(
        {
            "gen_ai.completion.0.role": "assistant",
            "gen_ai.completion.0.tool_calls.0.id": "call_1",
            "gen_ai.completion.0.tool_calls.0.name": "lookup",
            "gen_ai.completion.0.tool_calls.0.arguments": '{"id": 42}',
        }
    )

    assert json.loads(_end(span, exporter)["output"]) == [
        {
            "role": "assistant",
            "content": json.dumps({"name": "lookup", "arguments": '{"id": 42}'}),
            "tool_call_id": "call_1",
        }
    ]


def test_indexed_write_after_end_leaves_no_pending_fold():
    processor = SpanIOProcessor()
    provider = TracerProvider()
    provider.add_span_processor(processor)
    span = provider.get_tracer("test").start_span("third_party.chat")
    span.set_attribute("gen_ai.prompt.0.content", "hi")
    span.end()

    span.set_attribute("gen_ai.completion.0.content", "late")

    assert processor._pending_folds == {}


def test_pending_folds_of_spans_that_never_end_are_bounded(monkeypatch):
    monkeypatch.setattr(span_io_processor, "_MAX_PENDING_FOLDS", 2)
    processor = SpanIOProcessor()
    provider = TracerProvider()
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("test")
    spans = [tracer.start_span(f"stream.{i}") for i in range(3)]
    for span in spans:
        span.set_attribute("gen_ai.prompt.0.content", "hi")

    assert list(processor._pending_folds) == [span_io_processor._span_key(s.get_span_context()) for s in spans[1:]]


def test_pending_fold_of_a_span_that_is_dropped_without_ending_is_released():
    processor = SpanIOProcessor()
    provider = TracerProvider()
    provider.add_span_processor(processor)
    span = provider.get_tracer("test").start_span("abandoned.stream")
    span.set_attribute("gen_ai.prompt.0.content", "hi")
    assert processor._pending_folds

    del span
    gc.collect()

    assert processor._pending_folds == {}


def test_shutdown_drops_pending_folds():
    processor = SpanIOProcessor()
    provider = TracerProvider()
    provider.add_span_processor(processor)
    span = provider.get_tracer("test").start_span("stream")
    span.set_attribute("gen_ai.prompt.0.content", "hi")

    processor.shutdown()

    assert processor._pending_folds == {}


def test_oversized_folded_content_matches_messages_built_directly(monkeypatch):
    """Large folded fields are kept only to just over the content limit, which builds the same messages."""
    monkeypatch.setattr(span_io_processor, "get_conversation_max_len", lambda: 100)
    monkeypatch.setattr(message_builder, "get_conversation_max_len", lambda: 100)
    content, arguments = "x" * 5_000, '{"q": "' + "y" * 5_000 + '"}'
    span, exporter = _start_span()
    span.set_attribute("gen_ai.prompt.0.role", "user")
    span.set_attribute("gen_ai.prompt.0.content", content)
    span.set_attribute("gen_ai.completion.0.role", "assistant")
    span.set_attribute("gen_ai.completion.0.tool_calls.0.name", "lookup")
    span.set_attribute("gen_ai.completion.0.tool_calls.0.arguments", arguments)

    attrs = _end(span, exporter)

    assert attrs["input"] == build_messages([{"role": "user", "content": content}])
    assert attrs["output"] == build_messages([tool_call_entry("lookup", arguments)])
