"""on_end attribute rewrites reach the exporter.

OpenTelemetry >=1.43 makes an ended span's attributes immutable before on_end, so these rewrites must
replace the attributes rather than mutate them.
"""

from typing import Any, Dict, List, Sequence, Tuple

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from netra.instrumentation.http.headers import REDACTED
from netra.processors.instrumentation_span_processor import InstrumentationSpanProcessor
from netra.processors.span_io_processor import SpanIOProcessor


class _CollectingExporter(SpanExporter):  # type: ignore[misc]
    def __init__(self) -> None:
        self.spans: List[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS


def _provider(processors: Sequence[SpanProcessor]) -> Tuple[TracerProvider, _CollectingExporter]:
    provider = TracerProvider()
    for processor in processors:
        provider.add_span_processor(processor)
    exporter = _CollectingExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # last, like Netra's exporting processor
    return provider, exporter


def _export_one(processors: Sequence[SpanProcessor], attributes: Dict[str, Any]) -> ReadableSpan:
    provider, exporter = _provider(processors)
    span = provider.get_tracer("test").start_span("span")
    for key, value in attributes.items():
        span.set_attribute(key, value)
    span.end()
    return exporter.spans[0]


def test_sensitive_header_is_redacted_in_the_exported_span() -> None:
    exported = _export_one(
        [InstrumentationSpanProcessor()],
        {"http.request.header.authorization": ("Bearer secret-token",), "http.method": "GET"},
    )

    assert exported.attributes["http.request.header.authorization"] == (REDACTED,)
    assert exported.attributes["http.method"] == "GET"


def test_user_input_and_output_are_promoted_in_the_exported_span() -> None:
    # Registered after InstrumentationSpanProcessor, as in tracer.py.
    exported = _export_one(
        [InstrumentationSpanProcessor(), SpanIOProcessor()],
        {"netra.user.input": "the question", "netra.user.output": "the answer"},
    )

    assert exported.attributes["input"] == "the question"
    assert exported.attributes["output"] == "the answer"
    assert "netra.user.input" not in exported.attributes
    assert "netra.user.output" not in exported.attributes
