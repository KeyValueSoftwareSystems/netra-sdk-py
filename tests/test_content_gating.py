"""Tests that ``trace_content=False`` keeps prompts, function I/O and HTTP bodies off exported spans.

Two layers are covered:

* ``ContentGatingSpanProcessor`` strips content attributes from every span before
  export, whichever code wrote them.
* The decorators, the HTTP instrumentors and the OpenAI / Groq / LiteLLM /
  google-genai instrumentors skip building content at all when it is off.
"""

import asyncio
import importlib
import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, Iterator, Tuple
from unittest.mock import Mock, patch

import httpx
import pytest
import requests
from opentelemetry import context as context_api
from opentelemetry.attributes import BoundedAttributes
from opentelemetry.instrumentation import dbapi
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode

from netra.config import Config
from netra.content_capture import CONTENT_OVERRIDE_CONTEXT_KEY, is_content_capture_enabled
from netra.netra_logger import NOTICE_LOGGER_NAME
from netra.processors import ContentGatingSpanProcessor, InstrumentationSpanProcessor, SpanIOProcessor
from netra.processors.content_gating_span_processor import is_content_attribute

SECRET = "ZEBRA_SECRET_42"


@pytest.fixture
def content_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")


@pytest.fixture
def content_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "true")


@pytest.fixture
def gated_pipeline() -> Iterator[Tuple[Any, InMemorySpanExporter]]:
    """A provider wired like ``Tracer`` with ``trace_content=False``: I/O mapping, then gating, then export."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(InstrumentationSpanProcessor())
    provider.add_span_processor(SpanIOProcessor())
    provider.add_span_processor(ContentGatingSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider.get_tracer("test"), exporter
    provider.shutdown()


@pytest.fixture
def recording_span() -> Iterator[Any]:
    """A live, recording span with no gating processor, for testing source-level checks."""
    provider = TracerProvider()
    span = provider.get_tracer("test").start_span("s")
    yield span
    span.end()
    provider.shutdown()


def _exported_text(exporter: InMemorySpanExporter) -> str:
    parts = []
    for span in exporter.get_finished_spans():
        parts.append(span.name)
        parts.append(json.dumps(dict(span.attributes or {}), default=str))
        for event in span.events:
            parts.append(event.name)
            parts.append(json.dumps(dict(event.attributes or {}), default=str))
    return "\n".join(parts)


class TestIsContentAttribute:
    @pytest.mark.parametrize(
        "key",
        [
            "input",
            "output",
            "gen_ai.prompt.0.content",
            "gen_ai.completion.3.content",
            "gen_ai.completion.0.tool_call_id",
            "llm.prompts.0.content",
            "traceloop.entity.input",
            "gen_ai.input.messages",
            "lk.user_transcript",
            "lk.pii.chat_ctx",
            "lk.pii.function_tool.arguments",
            "pydantic_ai.user_prompt",
            "deepgram.agent.conversation.content",
            "netra.user.input",
            "netra.user.output",
            "conversation",
            "netra.prompt",
            "netra.negative_prompt",
            "retrieval.documents.0.content",
            "gen_ai.embeddings.2.text",
            "gen_ai.embeddings.2.vector",
            "tool.arguments",
            "tool.args",
            "tool.kwargs",
            "tool.result",
            "pydantic_ai.system_prompts.0",
            "pydantic_ai.tool_results.1",
            "pydantic_ai.request.parts.0.content",
            "pydantic_ai.request.parts.0.args",
            "pydantic_ai.response.parts.12.content",
            "pydantic_ai.response.parts.12.args",
            "pydantic_ai.content",
            "pydantic_ai.message",
            "pydantic_ai.value",
            "pydantic_ai.result",
            "gen_ai.agno.agentos.context",
            "gen_ai.codex.command",
            "gen_ai.codex.file_changes",
            "gen_ai.agent.instruction",
            "gen_ai.actions.state_delta",
            "hermes.title",
            "db.statement",
            "db.query.text",
            "db.statement.parameters",
            "url.query",
            "db.marqo.search.query",
            "db.chroma.query.where",
            "db.chroma.delete.where_document",
            "db.milvus.search.filter",
            "pinecone.query.filter",
            "pinecone.query.queries",
        ],
    )
    def test_content_keys(self, key: str) -> None:
        assert is_content_attribute(key)

    @pytest.mark.parametrize(
        "key",
        [
            "gen_ai.request.model",
            "gen_ai.usage.prompt_tokens",
            "gen_ai.prompt.0.role",
            "gen_ai.completion.0.finish_reason",
            "gen_ai.request.input.mime_type",
            "http.url",
            "http.status_code",
            "netra.entity.type",
            "netra.session_id",
            "netra.prompt.id",
            "netra.prompt.name",
            "netra.prompt.version",
            "netra.prompt.label",
            "tool.name",
            "tool.description",
            "pydantic_ai.system_prompts_count",
            "pydantic_ai.tool_results_count",
            "pydantic_ai.request.parts_count",
            "pydantic_ai.request.parts.0.type",
            "pydantic_ai.response.parts.0.tool_name",
            "gen_ai.codex.command.exit_code",
            "db.system",
            "db.name",
            "db.operation",
            "db.chroma.query.n_results",
            "db.milvus.search.result_count",
            "pinecone.query.top_k",
            "gen_ai.request.tools",
            "llm.chat.stop_sequences",
            "netra.custom.mine",
            "netra.entity.error",
        ],
    )
    def test_metadata_keys(self, key: str) -> None:
        assert not is_content_attribute(key)


class TestContentGatingSpanProcessor:
    def test_strips_content_keeps_metadata(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("llm", attributes={"input": SECRET}) as span:
            span.set_attribute("gen_ai.request.model", "gpt-x")
            span.set_attribute("gen_ai.prompt.0.role", "user")
            span.set_attribute("gen_ai.prompt.0.content", SECRET)
            span.set_attribute("gen_ai.completion.0.content", SECRET)
            span.set_attribute("gen_ai.usage.prompt_tokens", 7)
            span.set_attribute("output", SECRET)

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert exported.attributes["gen_ai.request.model"] == "gpt-x"
        assert exported.attributes["gen_ai.usage.prompt_tokens"] == 7
        # SpanIOProcessor folds the indexed messages into input/output, which are then stripped.
        assert not [key for key in exported.attributes if key.startswith(("gen_ai.prompt", "gen_ai.completion"))]
        assert "input" not in exported.attributes
        assert "output" not in exported.attributes

    def test_keeps_message_role_and_finish_reason_under_content_prefixes(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with provider.get_tracer("test").start_as_current_span("llm") as span:
            span.set_attribute("gen_ai.prompt.0.role", "user")
            span.set_attribute("gen_ai.prompt.0.content", SECRET)
            span.set_attribute("gen_ai.completion.0.finish_reason", "stop")
        provider.shutdown()

        (exported,) = exporter.get_finished_spans()
        assert dict(exported.attributes) == {
            "gen_ai.prompt.0.role": "user",
            "gen_ai.completion.0.finish_reason": "stop",
        }

    def test_strips_content_from_events(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("llm") as span:
            span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": SECRET, "kind": "prompt"})

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert exported.events[0].name == "gen_ai.content.prompt"
        assert exported.events[0].attributes["kind"] == "prompt"

    def test_override_context_keeps_content(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        token = context_api.attach(context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
        try:
            with tracer.start_as_current_span("allowed") as span:
                span.set_attribute("output", SECRET)
        finally:
            context_api.detach(token)
        with tracer.start_as_current_span("gated") as span:
            span.set_attribute("output", SECRET)

        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["allowed"].attributes["output"] == SECRET
        assert "output" not in spans["gated"].attributes

    def test_override_span_ids_released_on_end(self) -> None:
        processor = ContentGatingSpanProcessor()
        provider = TracerProvider()
        provider.add_span_processor(processor)
        token = context_api.attach(context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
        try:
            with provider.get_tracer("test").start_as_current_span("allowed"):
                assert len(processor._override_span_ids) == 1
        finally:
            context_api.detach(token)
        assert not processor._override_span_ids
        provider.shutdown()

    def test_override_span_ids_are_capped_for_spans_that_never_end(self) -> None:
        exporter = InMemorySpanExporter()
        processor = ContentGatingSpanProcessor()
        provider = TracerProvider()
        provider.add_span_processor(processor)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("test")
        override = context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True)
        with patch("netra.processors.content_gating_span_processor._MAX_OVERRIDE_SPANS", 2):
            spans = [tracer.start_span(name, context=override) for name in ("oldest", "middle", "newest")]
            assert len(processor._override_span_ids) == 2
        for span in spans:
            span.set_attribute("output", SECRET)
            span.end()
        provider.shutdown()

        recorded = {span.name: "output" in span.attributes for span in exporter.get_finished_spans()}
        # A span whose override was forgotten loses its content instead of exporting it by mistake.
        assert recorded == {"oldest": False, "middle": True, "newest": True}

    def test_only_crewai_task_spans_are_renamed(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        crewai = provider.get_tracer("opentelemetry.instrumentation.crewai.instrumentation")
        for tracer, name in (
            (crewai, f"{SECRET}.task"),
            (crewai, "Analyst.agent"),
            (provider.get_tracer("my_app"), "nightly.task"),
        ):
            tracer.start_span(name).end()
        override = context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True)
        crewai.start_span("Summarise.task", context=override).end()
        with patch("netra.processors.content_gating_span_processor._strip_span_attributes", side_effect=RuntimeError):
            crewai.start_span(f"{SECRET}.task").end()
        provider.shutdown()

        assert [span.name for span in exporter.get_finished_spans()] == [
            "crewai.task",
            "Analyst.agent",
            "nightly.task",
            "Summarise.task",
            "crewai.task",
        ]

    def test_user_set_io_and_conversation_stripped(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        """Values from Netra.set_input/set_output/add_conversation and SpanWrapper.set_prompt never export."""
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("agent") as span:
            span.set_attribute("netra.user.input", SECRET)  # Netra.set_input, promoted to input by SpanIOProcessor
            span.set_attribute("netra.user.output", SECRET)
            span.set_attribute("conversation", json.dumps([{"role": "user", "content": SECRET}]))
            span.set_attribute("netra.prompt", SECRET)
            span.set_attribute("netra.prompt.name", "support-bot")

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert exported.attributes["netra.prompt.name"] == "support-bot"

    def test_dspy_retrieval_and_embedding_text_stripped(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("dspy") as span:
            span.set_attribute("retrieval.documents.0.content", SECRET)
            span.set_attribute("gen_ai.embeddings.0.text", SECRET)
            span.set_attribute("gen_ai.request.model", "embed-x")

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert exported.attributes["gen_ai.request.model"] == "embed-x"

    def test_keeps_limits_and_dropped_counts(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(span_limits=SpanLimits(max_span_attributes=2, max_events=1))
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with provider.get_tracer("test").start_as_current_span("llm") as span:
            span.set_attribute("dropped_by_limit", 1)
            span.set_attribute("input", SECRET)
            span.set_attribute("gen_ai.request.model", "gpt-x")
            span.add_event("dropped_by_limit")
            span.add_event("prompt", {"gen_ai.prompt": SECRET, "kind": "prompt"})
        provider.shutdown()

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert dict(exported.attributes) == {"gen_ai.request.model": "gpt-x"}
        assert exported.dropped_attributes == 1
        assert exported.dropped_events == 1
        assert isinstance(exported._attributes, BoundedAttributes)
        assert dict(exported.events[0].attributes) == {"kind": "prompt"}

    def test_fails_closed_when_stripping_raises(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        with patch("netra.processors.content_gating_span_processor._without_content", side_effect=RuntimeError("boom")):
            with tracer.start_as_current_span("llm") as span:
                span.set_attribute("output", SECRET)
                span.add_event("e", {"gen_ai.prompt": SECRET})
                span.set_status(Status(StatusCode.ERROR, "upstream timed out"))

        (exported,) = exporter.get_finished_spans()
        assert not exported.attributes
        assert not exported.events
        assert exported.status.status_code is StatusCode.ERROR
        assert exported.status.description == "upstream timed out"

    def test_event_limits_and_dropped_count_survive(self) -> None:
        exporter = InMemorySpanExporter()
        provider = TracerProvider(span_limits=SpanLimits(max_event_attributes=2, max_attribute_length=20))
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with provider.get_tracer("test").start_as_current_span("llm") as span:
            span.add_event("gen_ai.user.message", {"dropped": 1, "role": "user", "content": SECRET}, timestamp=123)
        provider.shutdown()

        ((event,),) = [span.events for span in exporter.get_finished_spans()]
        assert dict(event.attributes) == {"role": "user"}
        assert event.dropped_attributes == 1
        assert event.timestamp == 123
        assert (event.attributes.maxlen, event.attributes.max_value_len) == (2, 20)

    @pytest.mark.parametrize(
        "name",
        [
            "gen_ai.system.message",
            "gen_ai.user.message",
            "gen_ai.assistant.message",
            "gen_ai.tool.message",
            "gen_ai.choice",
        ],
    )
    def test_message_events_keep_role_only(self, name: str, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("llm") as span:
            span.add_event(name, {"role": "user", "content": SECRET, "tool_calls": [SECRET]})

        (exported,) = exporter.get_finished_spans()
        assert [(event.name, dict(event.attributes)) for event in exported.events] == [(name, {"role": "user"})]

    @pytest.mark.parametrize(
        "name, metadata",
        [
            ("db.query.result", {"db.query.result.id": "doc-1", "db.query.result.distance": 0.2}),
            ("db.query.result", {"db.query.result.id": "doc-1", "db.query.result.score": 0.9}),
            ("db.query.result", {"_id": "doc-1", "_score": 0.9}),
            (
                "db.search.result",
                {"db.search.query.id": 0, "db.search.result.id": 7, "db.search.result.distance": "0.2"},
            ),
            ("db.query.embeddings", {}),
        ],
    )
    def test_vector_events_keep_ids_and_scores_only(
        self, name: str, metadata: Dict[str, Any], gated_pipeline: Tuple[Any, InMemorySpanExporter]
    ) -> None:
        tracer, exporter = gated_pipeline
        content = {
            "db.query.result.document": SECRET,
            "db.query.result.metadata": SECRET,
            "db.query.result.vector": (0.1, 0.2),
            "db.search.result.entity": SECRET,
            "db.query.embeddings.vector": "[0.1, 0.2]",
            "customer_field": SECRET,
        }
        with tracer.start_as_current_span("search") as span:
            span.add_event(name, {**metadata, **content})

        (exported,) = exporter.get_finished_spans()
        assert [(event.name, dict(event.attributes)) for event in exported.events] == [(name, metadata)]

    @pytest.mark.parametrize(
        "name, key", [("codex.steer", "content"), ("codex.plan", "text"), ("codex.reasoning", "summary")]
    )
    def test_codex_events_keep_metadata_only(
        self, name: str, key: str, gated_pipeline: Tuple[Any, InMemorySpanExporter]
    ) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("codex") as span:
            span.add_event(name, {key: SECRET, "item_id": "item-1"})

        (exported,) = exporter.get_finished_spans()
        assert [(event.name, dict(event.attributes)) for event in exported.events] == [(name, {"item_id": "item-1"})]

    def test_custom_data_and_errors_are_kept(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        kept = {
            "netra.custom.mine": SECRET,
            "gen_ai.request.tools": SECRET,
            "llm.chat.stop_sequences": (SECRET,),
        }
        with pytest.raises(ValueError):
            with tracer.start_as_current_span("agent", attributes=kept) as span:
                span.add_event("my.event", {"content": SECRET, "tool_calls": SECRET})
                raise ValueError(SECRET)

        (exported,) = exporter.get_finished_spans()
        assert {key: exported.attributes[key] for key in kept} == kept
        custom, error = exported.events
        assert dict(custom.attributes) == {"content": SECRET, "tool_calls": SECRET}
        assert error.attributes["exception.type"] == "ValueError"
        assert error.attributes["exception.message"] == SECRET
        assert SECRET in error.attributes["exception.stacktrace"]
        assert exported.status.status_code is StatusCode.ERROR

    @pytest.mark.parametrize(
        "key", ["http.url", "url.full", "http.target", "gen_ai.request.url", "gen_ai.request.file_type"]
    )
    @pytest.mark.parametrize(
        "url, recorded",
        [
            (f"https://api.example.com/search?q={SECRET}", "https://api.example.com/search"),
            (f"/search?q={SECRET}&next=/a?b", "/search"),
            ("https://api.example.com/search", "https://api.example.com/search"),
        ],
    )
    def test_url_query_is_trimmed(
        self, key: str, url: str, recorded: str, gated_pipeline: Tuple[Any, InMemorySpanExporter]
    ) -> None:
        tracer, exporter = gated_pipeline
        with tracer.start_as_current_span("GET") as span:
            span.set_attribute(key, url)
            span.set_attribute("url.query", f"q={SECRET}")

        (exported,) = exporter.get_finished_spans()
        assert exported.attributes[key] == recorded
        assert "url.query" not in exported.attributes

    def test_traced_sql_query_keeps_only_the_database_details(
        self, gated_pipeline: Tuple[Any, InMemorySpanExporter]
    ) -> None:
        tracer, exporter = gated_pipeline
        connection = sqlite3.connect(":memory:")
        provider = SimpleNamespace(get_tracer=lambda *args, **kwargs: tracer)
        traced = dbapi.instrument_connection(
            "test", connection, "sqlite", tracer_provider=provider, capture_parameters=True
        )
        traced.cursor().execute(f"SELECT '{SECRET}', ?", (SECRET,))
        connection.close()

        (exported,) = exporter.get_finished_spans()
        assert SECRET not in _exported_text(exporter)
        assert exported.attributes["db.system"] == "sqlite"

    def test_override_keeps_sql_urls_and_events(self, gated_pipeline: Tuple[Any, InMemorySpanExporter]) -> None:
        tracer, exporter = gated_pipeline
        attributes = {
            "db.statement": f"SELECT '{SECRET}'",
            "http.url": f"https://api.example.com/?q={SECRET}",
            "tool.arguments": SECRET,
        }
        token = context_api.attach(context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
        try:
            with tracer.start_as_current_span("allowed") as span:
                span.set_attributes(attributes)
                span.add_event("gen_ai.user.message", {"content": SECRET})
                span.add_event("db.query.result", {"customer_field": SECRET})
        finally:
            context_api.detach(token)

        (exported,) = exporter.get_finished_spans()
        assert {key: exported.attributes[key] for key in attributes} == attributes
        assert [dict(event.attributes) for event in exported.events] == [
            {"content": SECRET},
            {"customer_field": SECRET},
        ]


class TestTracerRegistration:
    def _installed(self, trace_content: Any) -> list:  # type: ignore[type-arg]
        from netra.tracer import Tracer

        cfg = Mock(spec=Config)
        cfg.app_name, cfg.environment, cfg.otlp_endpoint = "app", "test", None
        cfg.headers, cfg.resource_attributes, cfg.blocked_spans = {}, {}, []
        cfg.disable_batch, cfg.enable_scrubbing = True, False
        if trace_content is not None:
            cfg.trace_content = trace_content
        provider = Mock()
        provider._netra_processors_installed = False
        with (
            patch("netra.tracer.TracerProvider", return_value=provider),
            patch("netra.tracer.trace"),
            patch("netra.tracer.SimpleSpanProcessor"),
        ):
            Tracer(cfg)
        return [type(c.args[0]).__name__ for c in provider.add_span_processor.call_args_list]

    def test_installed_before_exporter_when_off(self) -> None:
        names = self._installed(False)
        assert "ContentGatingSpanProcessor" in names
        assert names.index("ContentGatingSpanProcessor") == len(names) - 2  # last before the exporter

    @pytest.mark.parametrize("trace_content", [True, None])
    def test_not_installed_when_on(self, trace_content: Any) -> None:
        assert "ContentGatingSpanProcessor" not in self._installed(trace_content)

    @pytest.mark.parametrize(
        "trace_content, has_earlier_processor, warned",
        [(False, True, True), (False, False, False), (True, True, False)],
    )
    def test_notice_when_processors_were_added_before_init_with_content_off(
        self, trace_content: bool, has_earlier_processor: bool, warned: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        from netra.tracer import Tracer

        cfg = Mock(spec=Config)
        cfg.app_name, cfg.environment, cfg.otlp_endpoint = "app", "test", None
        cfg.headers, cfg.resource_attributes, cfg.blocked_spans = {}, {}, []
        cfg.disable_batch, cfg.enable_scrubbing, cfg.trace_content = True, False, trace_content
        existing = TracerProvider()
        if has_earlier_processor:
            existing.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        with patch("netra.tracer.trace.get_tracer_provider", return_value=existing):
            Tracer(cfg)
        existing.shutdown()
        # The notice logger is the one that is visible without debug_mode.
        notices = " ".join(record.getMessage() for record in caplog.records if record.name == NOTICE_LOGGER_NAME)
        assert ("trace_content is off" in notices) is warned
        assert ("SQL and URL query strings" in notices) is warned

    def test_exporters_on_a_shared_provider(self) -> None:
        """Only an exporter that was added before Netra and sends immediately sees content."""
        received: Dict[str, Any] = {}

        def recording_exporter(name: str) -> Mock:
            def export(spans: Any) -> SpanExportResult:
                # Copied while exporting, because the span itself is cleaned afterwards.
                received[name] = [dict(span.attributes) for span in spans]
                return SpanExportResult.SUCCESS

            return Mock(spec=SpanExporter, export=export)

        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(recording_exporter("immediate")))
        provider.add_span_processor(BatchSpanProcessor(recording_exporter("batched"), schedule_delay_millis=3_600_000))
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(recording_exporter("added_later")))
        with provider.get_tracer("app").start_as_current_span("s") as span:
            span.set_attribute("input", "private")
            span.set_attribute("shop.order_id", "1")
        provider.force_flush()
        provider.shutdown()
        assert received == {
            "immediate": [{"input": "private", "shop.order_id": "1"}],
            "batched": [{"shop.order_id": "1"}],
            "added_later": [{"shop.order_id": "1"}],
        }


class TestCallAudio:
    @pytest.mark.parametrize("trace_content, captured", [(False, False), (True, True), (None, True)])
    def test_audio_endpoint_follows_trace_content(
        self, trace_content: Any, captured: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        url = "https://ingest.example/v1/audio/chunk"
        monkeypatch.setenv("NETRA_AUDIO_ENDPOINT", url)
        monkeypatch.setenv("NETRA_API_KEY", "key")
        monkeypatch.delenv("NETRA_TRACE_CONTENT", raising=False)

        config = Config(trace_content=trace_content)

        assert config.audio_endpoint() == (url if captured else None)
        assert config.audio_capture_enabled is captured


class TestContentCaptureSetting:
    def test_off(self, content_off: None) -> None:
        assert not is_content_capture_enabled()

    def test_override(self, content_off: None) -> None:
        ctx = context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True)
        assert is_content_capture_enabled(ctx)

    def test_default_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRACELOOP_TRACE_CONTENT", raising=False)
        assert is_content_capture_enabled()


class TestDecorators:
    def test_inputs_and_outputs_skipped(self, content_off: None, recording_span: Any) -> None:
        from netra.decorators import _add_output_attributes, _add_span_attributes

        def handle(patient_note: str) -> str:
            return patient_note

        _add_span_attributes(recording_span, handle, (SECRET,), {}, "workflow")
        _add_output_attributes(recording_span, SECRET)

        assert recording_span.attributes[f"{Config.LIBRARY_NAME}.entity.type"] == "workflow"
        assert "input" not in recording_span.attributes
        assert "output" not in recording_span.attributes

    def test_recorded_when_on(self, content_on: None, recording_span: Any) -> None:
        from netra.decorators import _add_output_attributes, _add_span_attributes

        def handle(patient_note: str) -> str:
            return patient_note

        _add_span_attributes(recording_span, handle, (SECRET,), {}, "workflow")
        _add_output_attributes(recording_span, SECRET)

        assert SECRET in recording_span.attributes["input"]
        assert SECRET in recording_span.attributes["output"]


class TestHttpBodies:
    def test_httpx(self, content_off: None, recording_span: Any) -> None:
        from netra.instrumentation.libraries.httpx import utils

        request = httpx.Request("POST", "https://api.example.com/v1", json={"note": SECRET})
        utils.set_span_input(recording_span, request)
        utils.set_span_output(recording_span, httpx.Response(200, json={"reply": SECRET}, request=request))
        assert "input" not in recording_span.attributes
        assert "output" not in recording_span.attributes

    def test_requests(self, content_off: None, recording_span: Any) -> None:
        from netra.instrumentation.libraries.requests import utils

        prepared = requests.Request("POST", "https://api.example.com/v1", json={"note": SECRET}).prepare()
        utils.set_span_input(recording_span, prepared)
        response = requests.Response()
        response.status_code, response._content = 200, json.dumps({"reply": SECRET}).encode()
        utils.set_span_output(recording_span, response)
        assert "input" not in recording_span.attributes
        assert "output" not in recording_span.attributes

    def test_fastapi(self, content_off: None, recording_span: Any) -> None:
        from netra.instrumentation.libraries.fastapi import utils

        scope = {"type": "http", "method": "POST", "path": "/chat", "headers": [], "query_string": b""}
        utils.set_span_input(recording_span, scope, json.dumps({"note": SECRET}).encode())
        utils.set_span_output(recording_span, 200, [], json.dumps({"reply": SECRET}).encode())
        assert "input" not in recording_span.attributes
        assert "output" not in recording_span.attributes

    def test_fastapi_middleware_does_not_buffer_bodies(self, content_off: None) -> None:
        from netra.instrumentation.libraries.fastapi import middleware as mw

        async def app(scope: Any, receive: Any, send: Any) -> None:
            await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": SECRET.encode()})

        async def receive() -> Dict[str, Any]:
            return {"type": "http.request", "body": SECRET.encode(), "more_body": False}

        async def send(message: Dict[str, Any]) -> None:
            return None

        scope = {"type": "http", "method": "POST", "path": "/chat", "headers": [], "query_string": b""}
        provider = TracerProvider()
        middleware = mw.NetraFastAPIMiddleware(app, provider.get_tracer("test"))
        with (
            patch.object(mw, "set_span_input") as set_input,
            patch.object(mw, "set_span_output") as set_output,
        ):
            asyncio.run(middleware(scope, receive, send))
        provider.shutdown()

        assert set_input.call_args.args[2] == b""
        assert set_output.call_args.args[3] == b""


class _StreamingResponse:
    """The parts of a streaming ``requests``/``httpx`` response the wrappers use."""

    status_code = 200
    headers = {"content-type": "text/plain"}
    content = SECRET.encode()

    def iter_content(self) -> Iterator[bytes]:
        yield SECRET.encode()

    def iter_bytes(self) -> Iterator[bytes]:
        yield SECRET.encode()

    async def aiter_bytes(self) -> Any:
        yield SECRET.encode()

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def _read_requests_stream(wrapper: Any) -> bytes:
    body = b"".join(wrapper.iter_content())
    wrapper.close()
    return body


def _read_httpx_stream(wrapper: Any) -> bytes:
    body = b"".join(wrapper.iter_bytes())
    wrapper.close()
    return body


def _read_async_httpx_stream(wrapper: Any) -> bytes:
    async def read() -> bytes:
        body = b"".join([chunk async for chunk in wrapper.aiter_bytes()])
        await wrapper.aclose()
        return body

    return asyncio.run(read())


class TestHttpStreams:
    """Each streaming wrapper decides once, when the stream opens, whether to record the body."""

    @pytest.fixture(
        params=[
            pytest.param(("requests", "StreamingWrapper", _read_requests_stream), id="requests"),
            pytest.param(("httpx", "StreamingWrapper", _read_httpx_stream), id="httpx"),
            pytest.param(("httpx", "AsyncStreamingWrapper", _read_async_httpx_stream), id="httpx-async"),
        ]
    )
    def stream(self, request: pytest.FixtureRequest) -> Tuple[Any, Any]:
        library, wrapper_name, read = request.param
        module = importlib.import_module(f"netra.instrumentation.libraries.{library}.wrappers")
        return getattr(module, wrapper_name), read

    def test_body_neither_buffered_nor_recorded_when_off(
        self, stream: Tuple[Any, Any], content_off: None, recording_span: Any
    ) -> None:
        wrapper_class, read = stream
        wrapper = wrapper_class(_StreamingResponse(), recording_span)

        assert read(wrapper) == SECRET.encode()
        assert wrapper._body_buffer.total_bytes == 0
        assert "output" not in recording_span.attributes

    def test_body_recorded_when_on(self, stream: Tuple[Any, Any], content_on: None, recording_span: Any) -> None:
        wrapper_class, read = stream
        read(wrapper_class(_StreamingResponse(), recording_span))
        assert SECRET in recording_span.attributes["output"]

    def test_stream_opened_under_override_is_recorded_after_it_ends(
        self, stream: Tuple[Any, Any], content_off: None, recording_span: Any
    ) -> None:
        wrapper_class, read = stream
        token = context_api.attach(context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
        try:
            wrapper = wrapper_class(_StreamingResponse(), recording_span)
        finally:
            context_api.detach(token)

        read(wrapper)
        assert SECRET in recording_span.attributes["output"]

    def test_stream_opened_before_override_stays_off(
        self, stream: Tuple[Any, Any], content_off: None, recording_span: Any
    ) -> None:
        wrapper_class, read = stream
        wrapper = wrapper_class(_StreamingResponse(), recording_span)
        token = context_api.attach(context_api.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
        try:
            read(wrapper)
        finally:
            context_api.detach(token)
        assert "output" not in recording_span.attributes


class TestLiveKitEvents:
    def test_event_is_forwarded_without_attributes_when_stripping_fails(
        self, content_off: None, recording_span: Any
    ) -> None:
        from netra.instrumentation.libraries.livekit import trace_processor

        trace_processor.SpanMappingProcessor._wrap_add_event(recording_span, Mock())
        with patch.object(trace_processor, "strip_event_attributes", side_effect=RuntimeError("boom")):
            recording_span.add_event("gen_ai.user.message", {"content": SECRET})

        (event,) = recording_span.events
        assert (event.name, dict(event.attributes)) == ("gen_ai.user.message", {})


def _chat_response() -> Dict[str, Any]:
    return {
        "model": "m-1",
        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        "choices": [{"message": {"role": "assistant", "content": SECRET}, "finish_reason": "stop"}],
    }


class TestLlmInstrumentors:
    @pytest.mark.parametrize(
        "module",
        [
            "netra.instrumentation.libraries.openai.utils",
            "netra.instrumentation.libraries.groq.utils",
            "netra.instrumentation.libraries.litellm.utils",
        ],
    )
    def test_chat_prompt_and_completion_skipped(self, module: str, content_off: None, recording_span: Any) -> None:
        utils = importlib.import_module(module)
        kwargs = {"model": "m-1", "messages": [{"role": "user", "content": SECRET}]}
        utils.set_request_attributes(recording_span, kwargs, "chat")
        utils.set_response_attributes(recording_span, _chat_response())

        attrs = dict(recording_span.attributes)
        assert SECRET not in json.dumps(attrs, default=str)
        assert attrs["gen_ai.request.model"] == "m-1"
        assert attrs["gen_ai.response.model"] == "m-1"

    @pytest.mark.parametrize(
        "module",
        [
            "netra.instrumentation.libraries.openai.utils",
            "netra.instrumentation.libraries.groq.utils",
            "netra.instrumentation.libraries.litellm.utils",
        ],
    )
    def test_chat_prompt_recorded_when_on(self, module: str, content_on: None, recording_span: Any) -> None:
        utils = importlib.import_module(module)
        utils.set_request_attributes(
            recording_span, {"model": "m-1", "messages": [{"role": "user", "content": SECRET}]}, "chat"
        )
        utils.set_response_attributes(recording_span, _chat_response())
        assert json.loads(recording_span.attributes["input"]) == [{"role": "user", "content": SECRET}]
        (reply,) = json.loads(recording_span.attributes["output"])
        assert (reply["role"], reply["content"]) == ("assistant", SECRET)

    def test_openai_responses_api_skipped(self, content_off: None, recording_span: Any) -> None:
        from netra.instrumentation.libraries.openai import utils

        utils.set_request_attributes(
            recording_span, {"model": "m-1", "instructions": SECRET, "input": SECRET}, "response"
        )
        utils.set_response_attributes(recording_span, {"model": "m-1", "output_text": SECRET})
        assert SECRET not in json.dumps(dict(recording_span.attributes), default=str)

    def test_google_genai_skipped(self, content_off: None, recording_span: Any) -> None:
        from netra.instrumentation.libraries.google_genai import utils

        utils.set_request_attributes(recording_span, (), {"model": "gemini-x", "contents": SECRET})
        part = SimpleNamespace(text=SECRET)
        response = SimpleNamespace(
            usage_metadata=SimpleNamespace(
                total_token_count=7,
                candidates_token_count=4,
                thoughts_token_count=None,
                cached_content_token_count=None,
                prompt_token_count=3,
            ),
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
        )
        utils.set_response_attributes(recording_span, response)
        utils.set_response_attributes(recording_span, SECRET)

        attrs = dict(recording_span.attributes)
        assert SECRET not in json.dumps(attrs, default=str)
        assert attrs["gen_ai.request.model"] == "gemini-x"
        assert attrs["gen_ai.usage.prompt_tokens"] == 3
