"""Run the attribute-writing code of the installed instrumentors and check that no content is exported.

``ContentGatingSpanProcessor`` recognises content by attribute key, so it misses content whenever a library
writes it under a key nobody listed. These tests call the libraries' own code instead of repeating their keys,
so a key that is added or renamed upstream fails here. Each case runs twice with ``trace_content`` off: without
the filter, to prove that the code really wrote the content, and with it.
"""

import asyncio
import importlib
import json
import sys
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from typing import Any, Callable, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.instrumentation.libraries.google_adk.wrappers import NoOpTracer, base_agent_run_async_wrapper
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
        wrapper._add_query_result_events(span, [{"id": 7, "note": SECRET}])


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
    assert "crewai.agent.llm" not in agent.attributes  # the whole client object, with its credentials
    assert task.attributes["crewai.task.id"] == "task-1"
    assert task.attributes["crewai.task.agent"] == "Analyst"


def test_weaviate_keeps_object_names_and_paging() -> None:
    kept = {key.rsplit(".", 1)[-1] for span in _export(_drive_weaviate, gated=True) for key in span.attributes}
    assert kept == _WEAVIATE_METADATA


def test_milvus_query_results_keep_only_the_id() -> None:
    (span,) = _export(_drive_milvus, gated=True)
    results = [dict(event.attributes) for event in span.events if event.name == "db.query.result"]
    assert results == [{"id": 7}]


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
        "lk.amd.transcript",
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
    "key",
    [
        "gen_ai.prompt.name",
        "gen_ai.embeddings.dimension.count",
        "gen_ai.agent.sub_agents.0.gen_ai.agent.name",
        # Only some versions of the CrewAI instrumentor write these: a number and a UUID
        "crewai.agent.max_execution_time",
        "crewai.agent.fingerprint",
        "crewai.crew.usage_metrics",
    ],
)
def test_swept_key_is_metadata(key: str) -> None:
    assert not is_content_attribute(key)


# The libraries below write spans with OpenTelemetry code of their own. None of them is a dependency of these
# tests, so the calls their code makes are repeated here; the version read is next to each one.


def _drive_adk(tracer: Any) -> None:
    """google-adk 1.18.0 and 2.17.1: ``trace_call_llm`` and ``trace_tool_call`` write to the current span."""
    adk_tracer = NoOpTracer()  # what the instrumentor replaces ADK's own tracer with

    async def run_async(*args: Any, **kwargs: Any) -> Any:
        with adk_tracer.start_as_current_span("call_llm"):
            span = trace.get_current_span()
            span.set_attribute("gcp.vertex.agent.invocation_id", "i-1")
            span.set_attribute("gcp.vertex.agent.session_id", "s-1")
            span.set_attribute("gcp.vertex.agent.event_id", "e-1")
            span.set_attribute("gcp.vertex.agent.llm_request", json.dumps({"contents": SECRET}))
            span.set_attribute("gcp.vertex.agent.llm_response", json.dumps({"text": SECRET}))
            span.set_attribute("gcp.vertex.agent.data", SECRET)
            span.set_attribute("adk.experimental.grounding.query_count", 1)
            span.set_attribute("adk.experimental.grounding.web_search_queries", [SECRET])
            span.set_attribute("adk.experimental.grounding.source_uris", [f"https://example.com/{SECRET}"])
        with adk_tracer.start_as_current_span("execute_tool search"):
            span = trace.get_current_span()
            span.set_attribute("gcp.vertex.agent.tool_call_args", json.dumps({"q": SECRET}))
            span.set_attribute("gcp.vertex.agent.tool_response", json.dumps({"r": SECRET}))
        yield SimpleNamespace(content=None)

    async def consume() -> None:
        agent = SimpleNamespace(name="root")
        context = SimpleNamespace(invocation_id="i-1", user_content=None)
        async for _ in base_agent_run_async_wrapper(tracer)(run_async, agent, (context,), {}):
            pass

    asyncio.run(consume())


def _drive_attributes(*spans: Dict[str, Any]) -> Driver:
    def drive(tracer: Any) -> None:
        for attributes in spans:
            with tracer.start_as_current_span("library span") as span:
                span.set_attributes(attributes)

    return drive


def _drive_llama_index_events(tracer: Any) -> None:
    """llama-index-observability-otel 0.8.0: every field of an event becomes an event attribute."""
    with tracer.start_as_current_span("OpenAI.chat") as span:
        span.add_event("LLMChatStartEvent", {"id_": "ev-1", "messages": SECRET, "model_dict.model": "m"})
        span.add_event("checkout", {"cart": "custom event of the application"})


_LIBRARY_SPANS = {
    # haystack-ai 2.20.0 and 3.6.0
    "haystack": (
        "haystack",
        {
            "haystack.pipeline.input_data": SECRET,
            "haystack.pipeline.output_data": SECRET,
            "haystack.component.input": SECRET,
            "haystack.component.output": SECRET,
            "haystack.agent.step.llm.input": SECRET,
            "haystack.agent.step.tool.result": SECRET,
        },
        {
            "haystack.tool.description": "Searches the web",
            "haystack.tool.call.id": "t-1",
            "haystack.tool.error": True,
            "haystack.agent.hook.point": "before_llm",
            "haystack.agent.hook.tool_budget.rejected_count": 2,
            "haystack.agent.hook.compaction.strategy": "pkg.Compactor",
            "haystack.agent.hook.compaction.triggered": True,
            "haystack.agent.hook.compaction.compacted": True,
            "haystack.agent.hook.compaction.target_tokens": 100,
            "haystack.agent.hook.compaction.estimated_context_tokens": 200,
            "haystack.component.name": "llm",
            "haystack.component.visits": 1,
            "haystack.pipeline.max_runs_per_component": 9,
        },
    ),
    # mistralai 1.12.0
    "mistral": (
        "mistralai_sdk_tracer",
        {"mistral_ai.tool.call.arguments": SECRET, "mistral_ai.function.call.arguments": SECRET},
        {"mistral_ai.message.id": "m-1", "mistral_ai.request.total_tokens": 7, "mistral_ai.error.message": "bad key"},
    ),
    # crewai 0.86.0 to 1.14.0, with share_crew=True
    "crewai-telemetry": (
        "crewai.telemetry",
        {
            "crew_agents": SECRET,
            "crew_tasks": SECRET,
            "crew_inputs": SECRET,
            "crew_output": SECRET,
            "crew_tasks_output": SECRET,
            "formatted_description": SECRET,
            "formatted_expected_output": SECRET,
            "task_output": SECRET,
            "inputs": SECRET,
            "crew_fingerprint_metadata": SECRET,
            "task_fingerprint_metadata": SECRET,
        },
        {"crew_id": "c-1", "crew_number_of_tasks": 2, "tool_name": "search"},
    ),
    # pydantic-ai-slim 1.0.0, 1.60.0 and 2.85.0
    "pydantic-ai": (
        "pydantic-ai",
        {
            "all_messages_events": SECRET,
            "final_result": SECRET,
            "tool_arguments": SECRET,
            "tool_response": SECRET,
            "events": SECRET,
            "model_request_parameters": SECRET,
            "pydantic_ai.all_messages": SECRET,
            "pydantic_ai.decision.state": SECRET,
            "prompt": SECRET,
            "transcript": SECRET,
            "process.command_line": SECRET,
            "file.path": SECRET,
            "approval_reviewer.arguments": SECRET,
            "tool_call_judge.arguments": SECRET,
            "image_generation_settings": SECRET,
            "transcription_settings": SECRET,
            "embedding_settings": SECRET,
            "added_in_a_later_release": SECRET,
        },
        {
            "agent_name": "a",
            "metadata": "chosen by the application",
            "tools": ("search",),
            "prompt_length": 5,
            "logfire.msg": "a run",
            "process.exit.code": 0,
            "file.size": 3,
            "image.0.media_type": "image/png",
            "pydantic_ai.tool.retry.attempt": 1,
            "netra.custom.order": "kept",
            "team.custom": "kept",
        },
    ),
    # litellm 1.80.0 and 1.115.1
    "litellm": (
        "litellm",
        {
            "llm.openai.messages": SECRET,
            "llm.openai.choices": SECRET,
            "llm.openai.prompt": SECRET,
            "llm.openai.stringified_raw_response": SECRET,
            "hidden_params": SECRET,
            "guardrail_response": SECRET,
            "response.token": SECRET,
            "request.body": SECRET,
            "input.value": SECRET,
            "output.value": SECRET,
            "langfuse.observation.input": SECRET,
            "langfuse.observation.output": SECRET,
            "litellm.guardrail.response": SECRET,
            "function_args": SECRET,
            "function_kwargs": SECRET,
            "metadata.mcp_tool_call_metadata": SECRET,
            "metadata.vector_store_request_metadata": SECRET,
            "metadata.prompt_management_metadata": SECRET,
            "metadata.routing_decision": SECRET,
            "metadata.requester_custom_headers": SECRET,
        },
        {
            "llm.openai.model": "gpt-x",
            "llm.request.type": "chat",
            "llm.is_streaming": "False",
            "metadata.requester_metadata": "chosen by the application",
            "metadata.user_api_key_team_id": "team-1",
        },
    ),
    # langsmith 0.18.3
    "langsmith": (
        "langsmith",
        {
            "gen_ai.request.extra_body": SECRET,
            "gen_ai.request.extra_query": SECRET,
            "langsmith.request.headers": SECRET,
            "gen_ai.prompt": SECRET,
        },
        {"langsmith.span.kind": "llm", "langsmith.metadata.team": "kept"},
    ),
    # chromadb 0.5.0 and 1.5.9
    "chroma": (
        "chromadb.telemetry.opentelemetry",
        {"where": SECRET, "where_document": SECRET},
        {"collection_id": "c-1", "n_results": 3},
    ),
    # anthropic 2.25.0, when the application opts in to content
    "anthropic": (
        "com.anthropic.sdk.python",
        {"anthropic.tool_result.content": SECRET},
        {"anthropic.request.id": "r-1"},
    ),
    # google-adk 2.17.1, when the application adds AutoTracingPlugin. An argument can have any name
    "adk-auto-tracing": (
        "google.adk.plugins.auto_tracing_plugin",
        {"adk.fn.arg.q": SECRET, "adk.fn.arg.exc_type": SECRET, "adk.fn.return": SECRET},
        {"adk.fn.exc_type": "ValueError", "adk.fn.exc_repr": "ValueError('bad date')"},
    ),
    # transformers 4.57.0
    "transformers": (
        "transformers.transformers.generation.utils.generate",
        {"args.1": SECRET, "kwargs.prompt": SECRET},
        {"function.name": "generate"},
    ),
}


def test_adk_writes_to_the_agent_span_are_not_exported() -> None:
    assert SECRET in _text(_export(_drive_adk, gated=False))

    (span,) = _export(_drive_adk, gated=True)

    assert SECRET not in _text([span])
    assert span.name == "ADK.Agent.root"
    kept = {key: value for key, value in span.attributes.items() if key.startswith(("gcp.", "adk."))}
    assert kept == {
        "adk.invocation_id": "i-1",  # written by Netra's wrapper
        "gcp.vertex.agent.invocation_id": "i-1",
        "gcp.vertex.agent.session_id": "s-1",
        "gcp.vertex.agent.event_id": "e-1",
        "adk.experimental.grounding.query_count": 1,
    }


@pytest.mark.parametrize("scope, content, metadata", _LIBRARY_SPANS.values(), ids=_LIBRARY_SPANS)
def test_library_span_keeps_only_metadata(scope: str, content: Dict[str, Any], metadata: Dict[str, Any]) -> None:
    drive = _drive_attributes({**content, **metadata})
    (written,) = _export(drive, gated=False, scope=scope)
    assert dict(written.attributes) == {**content, **metadata}

    (span,) = _export(drive, gated=True, scope=scope)

    assert dict(span.attributes) == metadata


@pytest.mark.parametrize("scope", ["litellm", "pydantic-ai", "chromadb.telemetry.opentelemetry", "transformers.x"])
def test_generic_content_keys_are_removed_on_library_scopes(scope: str) -> None:
    drive = _drive_attributes({"input": SECRET, "gen_ai.input.messages": SECRET, "gen_ai.request.model": "m"})

    (span,) = _export(drive, gated=True, scope=scope)

    assert dict(span.attributes) == {"gen_ai.request.model": "m"}


@pytest.mark.parametrize("key", ["inputs", "embeddings", "openai.input_transformations", "pydantic_ai.all_messages"])
def test_pydantic_ai_event_content_is_removed_and_custom_event_data_kept(key: str) -> None:
    def drive(tracer: Any) -> None:
        with tracer.start_as_current_span("agent run") as span:
            span.add_event("event", {key: SECRET, "cart": "custom"})

    (span,) = _export(drive, gated=True, scope="pydantic-ai")

    assert dict(span.events[0].attributes) == {"cart": "custom"}


def test_span_without_a_scope_keeps_its_metadata() -> None:
    span = ReadableSpan("checkout", attributes={"input": SECRET, "where": "warehouse 4"}, instrumentation_scope=None)

    ContentGatingSpanProcessor().on_end(span)

    assert dict(span.attributes) == {"where": "warehouse 4"}


def test_application_event_named_like_a_llama_index_event_is_kept() -> None:
    def drive(tracer: Any) -> None:
        with tracer.start_as_current_span("order") as span:
            span.add_event("OrderEvent", {"nodes": "3"})

    (span,) = _export(drive, gated=True, scope="shop.checkout")

    assert dict(span.events[0].attributes) == {"nodes": "3"}


def test_llama_index_event_fields_are_not_exported() -> None:
    (span,) = _export(_drive_llama_index_events, gated=True, scope="llamaindex.opentelemetry.tracer")

    assert [(event.name, dict(event.attributes)) for event in span.events] == [
        ("LLMChatStartEvent", {"id_": "ev-1"}),
        ("checkout", {"cart": "custom event of the application"}),
    ]


def test_application_spans_may_use_the_keys_of_library_scopes() -> None:
    """``where`` or ``final_result`` on a span of the application's own tracer is a custom attribute."""
    attributes = {
        "where": "warehouse 4",
        "final_result": "approved",
        "prompt": "none",
        "inputs": "3 files",
        "args.0": "x",
        "llm.team.budget": "low",
        "request.reason": "refund",
        "vendor.agent.llm_request": "unknown namespace",
    }

    (span,) = _export(_drive_attributes(attributes), gated=True, scope="shop.checkout")

    assert dict(span.attributes) == attributes


@pytest.mark.parametrize("key", ["llm.headers", "gen_ai.headers"])
def test_dspy_call_arguments_are_content(key: str) -> None:
    assert is_content_attribute(key)
