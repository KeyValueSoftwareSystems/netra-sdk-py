"""How the Google ADK spans end and when they are current, with fake ADK generators."""

import asyncio
import gc
import weakref
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, List, Optional

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries.google_adk import wrappers as adk_wrappers
from netra.instrumentation.libraries.google_adk.wrappers import (
    base_agent_run_async_wrapper,
    call_tool_async_wrapper,
    run_and_handle_error_wrapper,
)


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


def _event(text: str) -> Any:
    return SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text=text, function_call=None)]))


EVENTS = [_event("one"), _event("two"), _event("three")]


@pytest.fixture(params=[base_agent_run_async_wrapper, run_and_handle_error_wrapper], ids=["agent", "model"])
def open_stream(request: Any, tracer: Any) -> Callable[..., Any]:
    """Return the traced generator, which opens a span of its own for each event."""

    def open_stream(error: Optional[BaseException] = None) -> Any:
        async def generate(*args: Any) -> AsyncIterator[Any]:
            for event in EVENTS:
                tracer.start_span("inner").end()
                yield event
            if error is not None:
                raise error

        agent = SimpleNamespace(name="weather")
        return request.param(tracer)(generate, agent, (None, None, SimpleNamespace(model="gemini")), {})

    return open_stream


def _span(exporter: InMemorySpanExporter) -> Any:
    (span,) = [s for s in exporter.get_finished_spans() if s.name in ("ADK.Agent.weather", "gemini", "get_weather")]
    return span


def _assert_cancelled(span: Any) -> None:
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True


def test_span_is_current_only_while_an_event_is_produced(open_stream: Any, tracer: Any, exporter: Any) -> None:
    async def run() -> List[Any]:
        events = []
        with tracer.start_as_current_span("app") as app:
            async for event in open_stream():
                assert trace.get_current_span() is app
                events.append(event)
        return events

    assert asyncio.run(run()) == EVENTS
    parents = {s.parent.span_id for s in exporter.get_finished_spans() if s.name == "inner"}
    assert parents == {_span(exporter).context.span_id}


def test_stopped_early(open_stream: Any, tracer: Any, exporter: Any) -> None:
    async def run() -> None:
        with tracer.start_as_current_span("app") as app:
            async for _ in open_stream():
                break
            assert trace.get_current_span() is app

    asyncio.run(run())
    _assert_cancelled(_span(exporter))
    assert "one" in _span(exporter).attributes["output"]


def test_task_is_cancelled(open_stream: Any, exporter: Any) -> None:
    async def run() -> None:
        async for _ in open_stream(asyncio.CancelledError()):
            pass

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())
    _assert_cancelled(_span(exporter))


def test_failure_keeps_every_event(open_stream: Any, exporter: Any) -> None:
    """The model wrapper holds one event back, and lost it when the model failed."""
    events = []

    async def run() -> None:
        async for event in open_stream(ConnectionError("model is down")):
            events.append(event)

    with pytest.raises(ConnectionError, match="model is down"):
        asyncio.run(run())

    assert events == EVENTS
    span = _span(exporter)
    assert span.status.status_code == StatusCode.ERROR
    assert [e.attributes["exception.message"] for e in span.events if e.name == "exception"] == ["model is down"]
    assert "three" in span.attributes["output"]


def test_failed_call_does_not_keep_its_request_in_memory(tracer: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # A request that can't be read is logged with its error, which pytest's log capture keeps
    monkeypatch.setattr(adk_wrappers, "build_llm_request_for_trace", lambda request: {"contents": [], "config": {}})

    class Request:
        model = "gemini"

    async def fail(*args: Any) -> AsyncIterator[Any]:
        raise ConnectionError("model is down")
        yield

    async def call() -> Any:
        request = Request()
        try:  # ``pytest.raises`` keeps the traceback, and so this frame
            async for _ in run_and_handle_error_wrapper(tracer)(fail, None, (None, None, request), {}):
                pass
        except ConnectionError:
            pass
        return weakref.ref(request)

    gc.collect()
    gc.disable()  # So that only reference counts free the request
    try:
        assert asyncio.run(call())() is None
    finally:
        gc.enable()


def test_cancelled_tool(tracer: Any, exporter: Any) -> None:
    async def call_tool(*args: Any) -> None:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        tool = SimpleNamespace(name="get_weather")
        asyncio.run(call_tool_async_wrapper(tracer)(call_tool, None, (tool, {}, None), {}))
    _assert_cancelled(_span(exporter))
