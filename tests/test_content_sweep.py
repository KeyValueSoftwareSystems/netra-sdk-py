"""Run the attribute-writing code of the installed instrumentors and check that no content is exported.

``ContentGatingSpanProcessor`` recognises content by attribute key, so it misses content whenever a library
writes it under a key nobody listed. These tests call the libraries' own code instead of repeating their keys,
so a key that is added or renamed upstream fails here. Each case runs twice with ``trace_content`` off: without
the filter, to prove that the code really wrote the content, and with it.
"""

import importlib
import json
import sys
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.processors.content_gating_span_processor import ContentGatingSpanProcessor, is_content_attribute

pytestmark = pytest.mark.unit

SECRET = "ZEBRA-7731"
CREWAI_SCOPE = "opentelemetry.instrumentation.crewai.instrumentation"

Driver = Callable[[Any], None]


@pytest.fixture(autouse=True)
def _content_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")


def _import_instrumentor(name: str) -> Any:
    """Import a module of an instrumentor, with stubs for the client library when that isn't installed.

    The functions called here only read plain arguments, so the client library itself is never used.
    """
    with patch.dict(sys.modules):
        while True:
            try:
                return importlib.import_module(name)
            except ModuleNotFoundError as error:
                missing = error.name or ""
                if not missing or missing.startswith("opentelemetry") or missing in sys.modules:
                    raise
                sys.modules[missing] = MagicMock(__path__=[], __spec__=ModuleSpec(missing, None), VERSION=(1, 0))


def _export(driver: Driver, gated: bool, scope: str = "test") -> List[ReadableSpan]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    if gated:
        provider.add_span_processor(ContentGatingSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    driver(provider.get_tracer(scope))
    provider.shutdown()
    return list(exporter.get_finished_spans())


def _text(spans: List[ReadableSpan]) -> str:
    return json.dumps(
        [
            [span.name, dict(span.attributes or {}), [[e.name, dict(e.attributes or {})] for e in span.events]]
            for span in spans
        ],
        default=str,
    )


def _crewai_objects() -> Dict[str, Any]:
    """Stand-ins with the class names and fields the CrewAI instrumentor reads."""
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2)
    agent_fields = dict(
        id="agent-1",
        role="Analyst",
        goal=SECRET,
        backstory=SECRET,
        cache=True,
        verbose=False,
        allow_delegation=False,
        tools=[],
        max_iter=3,
        config=None,
        llm=SimpleNamespace(model="gpt-x"),
        _token_process=SimpleNamespace(get_summary=lambda: usage),
    )
    agent = type("Agent", (SimpleNamespace,), {})(**agent_fields)
    task_fields = dict(
        id="task-1",
        agent=agent,
        description=f"Summarise {SECRET}",
        expected_output=SECRET,
        async_execution=False,
        human_input=False,
        tools=[],
        output_file=f"{SECRET}.md",
    )
    task = type("Task", (SimpleNamespace,), {})(**task_fields)
    crew_fields = dict(id="crew-1", name="support", process="sequential", tasks=[task], agents=[agent])
    crew = type("Crew", (SimpleNamespace,), {})(**crew_fields)
    return {"agent": agent, "task": task, "crew": crew}


def _drive_crewai(tracer: Any) -> None:
    crewai = _import_instrumentor(CREWAI_SCOPE)
    objects = _crewai_objects()
    result = type("CrewOutput", (), {"tasks_output": [SECRET], "token_usage": "7", "__str__": lambda self: SECRET})()
    for wrapper, instance, value in (
        (crewai.wrap_kickoff, objects["crew"], result),
        (crewai.wrap_agent_execute_task, objects["agent"], SECRET),
        (crewai.wrap_task_execute, objects["task"], SECRET),
    ):
        wrapper(tracer, None, None)(lambda *args, value=value, **kwargs: value, instance, (), {})


# Weaviate arguments that name or page through objects. Every other argument is given the secret.
_WEAVIATE_METADATA = {
    "additional_properties",
    "after",
    "class_name",
    "consistency_level",
    "include_vector",
    "limit",
    "name",
    "node_name",
    "offset",
    "return_metadata",
    "return_properties",
    "return_references",
    "tenant",
    "uuid",
    "with_vector",
}


def _drive_weaviate(tracer: Any) -> None:
    wrapper = _import_instrumentor("opentelemetry.instrumentation.weaviate.wrapper")
    for instrumentor in wrapper._Instrumentor.__subclasses__():
        for method, arguments in instrumentor.mapped_attributes.items():
            with tracer.start_as_current_span(f"{instrumentor.namespace}.{method}") as span:
                values = [name if name in _WEAVIATE_METADATA else {"note": SECRET} for name in arguments]
                instrumentor().instrument(method, span, values, {})


def _drive_redis_search(tracer: Any) -> None:
    util = _import_instrumentor("opentelemetry.instrumentation.redis.util")
    with tracer.start_as_current_span("redis.search") as span:
        # A document field may have the name of a metadata key.
        response = [1, "doc-1", ["note", SECRET, "total", SECRET]]
        util._add_search_attributes(span, response, ("FT.SEARCH", "notes-index", f"@note:{SECRET}"))


def _drive_bedrock_guardrail(tracer: Any) -> None:
    guardrail = _import_instrumentor("opentelemetry.instrumentation.bedrock.guardrail")
    assessment = {"wordPolicy": {"customWords": [{"match": SECRET}]}}
    trace = {"inputAssessment": {"guard-1": assessment}, "outputAssessments": {"guard-1": [assessment]}}
    with tracer.start_as_current_span("bedrock.converse") as span:
        guardrail.guardrail_converse(span, {"trace": {"guardrail": trace}}, "aws", "model-x", MagicMock())


def _drive_click(tracer: Any) -> None:
    instrumentation = _import_instrumentor("opentelemetry.instrumentation.click")
    context = SimpleNamespace(info_name="import-notes", obj=None)
    with patch.object(sys, "argv", ["notes-cli", "--note", SECRET]):
        instrumentation._command_invoke_wrapper(
            lambda *args, **kwargs: None, instrumentation.click.Command("import-notes"), (context,), {}, tracer
        )


def _drive_chroma(tracer: Any) -> None:
    wrapper = _import_instrumentor("opentelemetry.instrumentation.chromadb.wrapper")
    filters = {"where": {"note": SECRET}, "where_document": {"$contains": SECRET}}
    with tracer.start_as_current_span("chroma") as span:
        wrapper._set_get_attributes(span, filters)
        wrapper._set_query_attributes(span, filters)
        wrapper._set_delete_attributes(span, filters)
        result = {"ids": [["doc-1"]], "distances": [[0.2]], "metadatas": [[{"note": SECRET}]], "documents": [[SECRET]]}
        wrapper._add_query_result_events(span, result)


def _drive_milvus(tracer: Any) -> None:
    wrapper = _import_instrumentor("opentelemetry.instrumentation.milvus.wrapper")
    with tracer.start_as_current_span("milvus") as span:
        for set_attributes in (
            wrapper._set_search_attributes,
            wrapper._set_query_attributes,
            wrapper._set_delete_attributes,
        ):
            set_attributes(span, {"filter": f"note == '{SECRET}'", "data": [[0.1]]})
        wrapper._add_query_result_events(span, [{"note": SECRET}])


def _drive_pinecone(tracer: Any) -> None:
    handlers = _import_instrumentor("opentelemetry.instrumentation.pinecone.query_handlers")
    with tracer.start_as_current_span("pinecone.query") as span:
        handlers.set_query_input_attributes(span, {"filter": {"note": SECRET}, "top_k": 3})


def _drive_marqo(tracer: Any) -> None:
    wrapper = _import_instrumentor("opentelemetry.instrumentation.marqo.wrapper")
    with tracer.start_as_current_span("marqo.search") as span:
        wrapper._set_search_attributes(span, {"q": SECRET})
        wrapper._set_search_result_attributes(span, {"hits": [{"_id": "doc-1", "note": SECRET}]})


def _drive_lancedb(tracer: Any) -> None:
    wrapper = _import_instrumentor("opentelemetry.instrumentation.lancedb.wrapper")
    with tracer.start_as_current_span("lancedb") as span:
        wrapper._set_search_attributes(span, {"query": SECRET})
        wrapper._set_delete_attributes(span, {"where": f"note = '{SECRET}'"})


def _drive_speech(tracer: Any) -> None:
    from netra.instrumentation.libraries.deepgram import utils as deepgram
    from netra.instrumentation.libraries.elevenlabs import utils as elevenlabs

    kwargs = {"callback": f"https://hooks.example.com/cb?note={SECRET}", "extra": SECRET, "text": SECRET}
    for set_request_attributes in (deepgram.set_request_attributes, elevenlabs.set_request_attributes):
        with tracer.start_as_current_span("speech") as span:
            set_request_attributes(span, kwargs)


@pytest.mark.parametrize(
    "driver, scope",
    [
        pytest.param(_drive_crewai, CREWAI_SCOPE, id="crewai"),
        pytest.param(_drive_weaviate, "test", id="weaviate"),
        pytest.param(_drive_redis_search, "test", id="redis-search"),
        pytest.param(_drive_bedrock_guardrail, "test", id="bedrock-guardrail"),
        pytest.param(_drive_click, "test", id="click"),
        pytest.param(_drive_chroma, "test", id="chroma"),
        pytest.param(_drive_milvus, "test", id="milvus"),
        pytest.param(_drive_pinecone, "test", id="pinecone"),
        pytest.param(_drive_marqo, "test", id="marqo"),
        pytest.param(_drive_lancedb, "test", id="lancedb"),
        pytest.param(_drive_speech, "test", id="deepgram-elevenlabs"),
    ],
)
def test_instrumentor_content_is_not_exported(driver: Driver, scope: str) -> None:
    assert SECRET in _text(_export(driver, gated=False, scope=scope))
    assert SECRET not in _text(_export(driver, gated=True, scope=scope))


def test_crewai_keeps_names_settings_and_usage() -> None:
    crew, agent, task = _export(_drive_crewai, gated=True, scope=CREWAI_SCOPE)

    assert [crew.name, agent.name, task.name] == ["crewai.workflow", "Analyst.agent", "crewai.task"]
    assert crew.attributes["crewai.crew.name"] == "support"
    assert crew.attributes["crewai.crew.process"] == "sequential"
    assert crew.attributes["crewai.crew.token_usage"] == "7"
    assert agent.attributes["crewai.agent.role"] == "Analyst"
    assert "gpt-x" in agent.attributes["crewai.agent.llm"]
    assert task.attributes["crewai.task.id"] == "task-1"
    assert task.attributes["crewai.task.agent"] == "Analyst"


def test_weaviate_keeps_object_names_and_paging() -> None:
    kept = {key.rsplit(".", 1)[-1] for span in _export(_drive_weaviate, gated=True) for key in span.attributes}
    assert kept == _WEAVIATE_METADATA


def test_redis_search_keeps_index_and_total() -> None:
    (span,) = _export(_drive_redis_search, gated=True)
    assert dict(span.attributes) == {"redis.search.index": "notes-index", "redis.search.total": 1}


def test_click_keeps_command_and_exit_code() -> None:
    (span,) = _export(_drive_click, gated=True)
    assert span.name == "import-notes"
    assert span.attributes["process.executable.name"] == "notes-cli"
    assert span.attributes["process.exit.code"] == 0


def test_speech_callback_keeps_host_and_path() -> None:
    for span in _export(_drive_speech, gated=True):
        assert span.attributes["gen_ai.request.callback"] == "https://hooks.example.com/cb"


def test_hermes_approval_description_is_not_recorded() -> None:
    from netra.instrumentation.libraries.hermes_agent import utils

    def drive(tracer: Any) -> None:
        with tracer.start_as_current_span("hermes-agent.approval") as span:
            utils.set_approval_request_attributes(span, "shell:rm", SECRET, SECRET)

    (span,) = _export(drive, gated=False)
    assert SECRET not in _text([span])
    assert span.attributes["gen_ai.hermes_agent.approval.pattern_key"] == "shell:rm"


@pytest.mark.parametrize(
    "key",
    [
        # Written by livekit-agents, which isn't a dependency of these tests (checked at 1.8.11 and 1.6)
        "lk.response.function_calls",
        "lk.pii.rpc.payload",
        "gen_ai.evaluation.explanation",
        "gen_ai.retrieval.documents",
        "gen_ai.memory.records",
        "gen_ai.prompt.variable.role",
        # Written by traceloop-sdk's guardrails when an application calls them itself
        "gen_ai.guardrail.input",
        "gen_ai.guardrail.output",
        # Skipped by their instrumentors while content is off; the filter is the second check
        "gen_ai.task.input",
        "gen_ai.task.output",
        "mcp.response.value",
        "gen_ai.claude_code.permission_denials",
        "gen_ai.agent.sub_agents.0.gen_ai.agent.instruction",
        "gen_ai.agent.sub_agents.1.gen_ai.agent.sub_agents.0.gen_ai.agent.instruction",
        "gen_ai.hermes_agent.approval.description",
        # Free-form namespaces: an unknown key counts as content
        "crewai.task.some_new_field",
        "db.weaviate.collections.query.fetch_objects.some_new_field",
        "weaviate.collections.data.insert.some_new_field",
        "redis.search.xdoc_1.index",
    ],
)
def test_swept_key_is_content(key: str) -> None:
    assert is_content_attribute(key)


@pytest.mark.parametrize(
    "key", ["gen_ai.prompt.name", "gen_ai.embeddings.dimension.count", "gen_ai.agent.sub_agents.0.gen_ai.agent.name"]
)
def test_swept_key_is_metadata(key: str) -> None:
    assert not is_content_attribute(key)
