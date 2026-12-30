"""Pydantic AI runs against the installed library, with its own fake models.

Netra used to replace ``run_sync`` with its own event loop handling, to return its own objects instead
of the library's, and to count the tokens of a run on several spans.
"""

import asyncio
import gc
from typing import Any, Dict, Iterator, List, Type

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries.pydantic_ai import NetraPydanticAIInstrumentor
from netra.instrumentation.libraries.pydantic_ai_slim import NetraPydanticAISlimInstrumentor

pydantic_ai = pytest.importorskip("pydantic_ai", exc_type=ImportError)

from pydantic_ai.models.function import FunctionModel  # noqa: E402
from pydantic_ai.models.test import TestModel  # noqa: E402
from pydantic_ai.result import StreamedRunResult  # noqa: E402
from pydantic_ai.run import AgentRunResult  # noqa: E402

PROMPT_TOKENS = "gen_ai.usage.prompt_tokens"
COMPLETION_TOKENS = "gen_ai.usage.completion_tokens"


@pytest.fixture(params=[NetraPydanticAIInstrumentor, NetraPydanticAISlimInstrumentor], ids=["full", "slim"])
def instrumentor_class(request: Any) -> Type[BaseInstrumentor]:
    return request.param


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


@pytest.fixture(autouse=True)
def instrumentor(instrumentor_class: Any, exporter: InMemorySpanExporter) -> Iterator[BaseInstrumentor]:
    """Instrument without the check of the installed distribution, which is the slim one or the full one."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = instrumentor_class()
    instrumentor._instrument(tracer_provider=provider)
    yield instrumentor
    instrumentor._uninstrument()


def _agent(**kwargs: Any) -> Any:
    agent: Any = pydantic_ai.Agent(TestModel(custom_output_text="Hello"), **kwargs)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return "Sunny"

    return agent


def _failing_agent() -> Any:
    def fail(*args: Any) -> Any:
        raise ConnectionError("model is down")

    return pydantic_ai.Agent(FunctionModel(fail))


def _spans(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    return {span.name.removeprefix("pydantic_ai."): span for span in exporter.get_finished_spans()}


def _assert_tokens_on_one_span(exporter: InMemorySpanExporter, name: str) -> None:
    """The model is called twice: once to call the tool, and once to answer."""
    with_tokens = [s for s in exporter.get_finished_spans() if {PROMPT_TOKENS, COMPLETION_TOKENS} & s.attributes.keys()]
    assert [span.name for span in with_tokens] == [f"pydantic_ai.{name}"]
    (span,) = with_tokens
    node_spans = [s for s in exporter.get_finished_spans() if s.name == "pydantic_ai.node.call_tools"]
    assert int(span.attributes[PROMPT_TOKENS]) > 100
    assert int(span.attributes[COMPLETION_TOKENS]) > 0
    if name == "agent.run":
        requests = [int(node.attributes["pydantic_ai.usage.request_tokens"]) for node in node_spans]
        assert int(span.attributes[PROMPT_TOKENS]) == sum(requests)
    # Netra prices the tokens by the model on the same span
    assert span.attributes["gen_ai.request.model"] == "test"


def _assert_failed(span: Any, message: str) -> None:
    assert span.status.status_code == StatusCode.ERROR
    assert [e.attributes["exception.message"] for e in span.events if e.name == "exception"] == [message]


async def _stream(agent: Any, texts: List[str], error: Any = None) -> Any:
    async with agent.run_stream("hi") as result:
        async for text in result.stream_text():
            texts.append(text)
            if error is not None:
                raise error
        return result


def test_run(exporter: Any) -> None:
    result = asyncio.run(_agent().run("hi"))

    assert type(result) is AgentRunResult
    assert result.output == "Hello"
    _assert_tokens_on_one_span(exporter, "agent.run")
    spans = _spans(exporter)
    assert spans["agent.run"].status.status_code == StatusCode.OK
    assert "Hello" in spans["agent.run"].attributes["output"]
    assert spans["agent.iter"].parent.span_id == spans["agent.run"].context.span_id


def test_run_sync(exporter: Any) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = _agent().run_sync("hi")
        assert asyncio.get_event_loop_policy().get_event_loop() is loop
        assert not loop.is_closed()
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert type(result) is AgentRunResult
    assert result.output == "Hello"
    _assert_tokens_on_one_span(exporter, "agent.run")
    spans = _spans(exporter)
    assert spans["agent.run"].parent.span_id == spans["agent.run_sync"].context.span_id
    assert spans["agent.run_sync"].status.status_code == StatusCode.OK


def test_run_sync_inside_a_running_loop_raises_the_librarys_error(instrumentor: Any) -> None:
    async def run(agent: Any) -> Any:
        return agent.run_sync("hi")

    errors = []
    for is_instrumented in (True, False):
        if not is_instrumented:
            instrumentor._uninstrument()
        with pytest.raises(Exception) as error:
            asyncio.run(run(_agent()))
        errors.append((type(error.value), str(error.value)))
        gc.collect()

    assert errors[0] == errors[1]


def test_run_stream(exporter: Any) -> None:
    texts: List[str] = []
    result = asyncio.run(_stream(_agent(), texts))

    assert type(result) is StreamedRunResult
    assert texts[-1] == "Hello"
    _assert_tokens_on_one_span(exporter, "agent.run_stream")
    spans = _spans(exporter)
    assert spans["agent.run_stream"].status.status_code == StatusCode.OK
    assert spans["agent.iter"].parent.span_id == spans["agent.run_stream"].context.span_id


def test_run_stream_leaves_no_span_current(tracer: Any) -> None:
    async def run() -> None:
        with tracer.start_as_current_span("app") as app:
            async with _agent().run_stream("hi") as result:
                await result.get_output()
            assert trace.get_current_span() is app

    asyncio.run(run())


def test_iterating_a_run_counts_each_model_call_once(exporter: Any) -> None:
    async def iterate() -> List[str]:
        async with _agent().iter("hi") as run:
            return [type(node).__name__ async for node in run]

    assert asyncio.run(iterate())[-1] == "End"
    with_tokens = [span.name for span in exporter.get_finished_spans() if PROMPT_TOKENS in span.attributes]
    assert with_tokens == ["pydantic_ai.node.call_tools"] * 2


def test_agent_iterated_inside_a_tool_keeps_its_own_tokens(exporter: Any) -> None:
    outer = pydantic_ai.Agent(TestModel())

    @outer.tool_plain
    async def ask_other_agent() -> str:
        async with _agent().iter("hi") as run:
            async for _ in run:
                pass
        return "done"

    asyncio.run(outer.run("hi"))

    with_tokens = [span.name for span in exporter.get_finished_spans() if PROMPT_TOKENS in span.attributes]
    assert sorted(with_tokens) == ["pydantic_ai.agent.run", *["pydantic_ai.node.call_tools"] * 2]


def test_model_fails(exporter: Any) -> None:
    with pytest.raises(ConnectionError, match="model is down"):
        _failing_agent().run_sync("hi")

    for name in ("agent.run_sync", "agent.run", "agent.iter"):
        _assert_failed(_spans(exporter)[name], "model is down")


def test_run_stream_fails_to_start(exporter: Any) -> None:
    async def fail(*args: Any) -> Any:
        raise ConnectionError("model is down")
        yield

    with pytest.raises(ConnectionError, match="model is down"):
        asyncio.run(_stream(pydantic_ai.Agent(FunctionModel(stream_function=fail)), []))

    _assert_failed(_spans(exporter)["agent.run_stream"], "model is down")


def test_app_raises_while_streaming(exporter: Any) -> None:
    with pytest.raises(ValueError, match="app bug"):
        asyncio.run(_stream(_agent(), [], ValueError("app bug")))

    _assert_failed(_spans(exporter)["agent.run_stream"], "app bug")


def test_cancelled_run(exporter: Any) -> None:
    async def wait(*args: Any) -> Any:
        await asyncio.sleep(5)

    async def run() -> None:
        await asyncio.wait_for(pydantic_ai.Agent(FunctionModel(wait)).run("hi"), timeout=0.05)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run())

    span = _spans(exporter)["agent.run"]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True


@pytest.mark.parametrize("is_sync", [False, True], ids=["run", "run_sync"])
def test_agent_is_named_after_the_callers_variable(is_sync: bool) -> None:
    async def run() -> Any:
        weather_agent = _agent()
        await weather_agent.run("hi")
        return weather_agent

    def run_sync() -> Any:
        weather_agent = _agent()
        weather_agent.run_sync("hi")
        return weather_agent

    agent = run_sync() if is_sync else asyncio.run(run())

    assert agent.name == "weather_agent"


def test_unreadable_result_does_not_fail_the_run(exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise TypeError("telemetry bug")

    module = "netra.instrumentation.libraries.pydantic_ai.wrappers"
    for name in ("set_node_attributes", "set_pydantic_response_attributes", "_set_run_usage", "_user_message"):
        monkeypatch.setattr(f"{module}.{name}", fail)

    assert _agent().run_sync("hi").output == "Hello"
    assert {span.status.status_code for span in exporter.get_finished_spans()} == {StatusCode.OK}


def test_content_off(exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    _agent().run_sync("my question")
    asyncio.run(_stream(_agent(), []))
    with pytest.raises(ValueError, match="app bug"):
        asyncio.run(_stream(_agent(), [], ValueError("app bug")))

    recorded = str([dict(span.attributes) for span in exporter.get_finished_spans()])
    assert PROMPT_TOKENS in recorded
    for content in ("my question", "Hello", "Sunny"):
        assert content not in recorded


def test_uninstrument(instrumentor: Any, exporter: Any) -> None:
    instrumentor._uninstrument()
    agent = _agent()

    assert agent.run_sync("hi").output == "Hello"
    assert asyncio.run(agent.run("hi")).output == "Hello"
    asyncio.run(_stream(agent, []))
    assert exporter.get_finished_spans() == ()
