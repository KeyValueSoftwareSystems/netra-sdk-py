"""How Agno runs end their spans, against the installed ``agno`` with a fake model.

Agno reports a failed run in its last event, or in the status of its result, instead of raising.
"""

import asyncio
import gc
from importlib import import_module
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, Iterator, List

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries import agno
from netra.instrumentation.libraries.agno import NetraAgnoInstrumentor
from netra.instrumentation.libraries.agno.wrappers import (
    agent_run_wrapper,
    tool_aexecute_wrapper,
    workflow_run_wrapper,
)

_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))

pytestmark = pytest.mark.usefixtures("loopback_only")
both = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


@pytest.fixture
def spans() -> Iterator[Dict[str, Any]]:
    """The finished spans by name, read when the test looks at them."""
    _EXPORTER.clear()

    class Spans(Dict[str, Any]):
        def __missing__(self, name: str) -> Any:
            (span,) = [span for span in _EXPORTER.get_finished_spans() if span.name == name]
            return span

    yield Spans()
    _EXPORTER.clear()


def _exceptions(span: Any) -> List[Any]:
    return [event.attributes["exception.message"] for event in span.events if event.name == "exception"]


def _assert_failed(span: Any, message: str) -> None:
    assert span.status.status_code == StatusCode.ERROR
    assert _exceptions(span) == [message]


def _assert_cancelled(span: Any) -> None:
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True


class TestInstalledAgno:
    @pytest.fixture(autouse=True)
    def instrumented(self) -> None:
        """Instrument once for the whole session: ``uninstrument`` doesn't remove Agno's wrappers."""
        pytest.importorskip("agno.agent")
        NetraAgnoInstrumentor().instrument(tracer_provider=_PROVIDER)

    def _agent(self, fails: bool = False, **kwargs: Any) -> Any:
        from agno.agent import Agent
        from agno.models.base import Model
        from agno.models.response import ModelResponse

        class FakeModel(Model):  # type: ignore[misc]
            def invoke(self, *args: Any, **kwargs: Any) -> Any:
                if fails:
                    raise ConnectionError("model is down")
                return ModelResponse(role="assistant", content="Hello")

            async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
                return self.invoke()

            def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
                yield ModelResponse(role="assistant", content="Hel")
                if fails:
                    raise ConnectionError("model is down")
                yield ModelResponse(content="lo")

            async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
                for response in self.invoke_stream():
                    yield response

            def _parse_provider_response(self, response: Any, **kwargs: Any) -> Any:
                return response

            def _parse_provider_response_delta(self, response: Any) -> Any:
                return response

        return Agent(name="greeter", model=FakeModel(id="fake-model"), telemetry=False, **kwargs)

    def _run(self, agent: Any, is_async: bool) -> Any:
        return asyncio.run(agent.arun("hi")) if is_async else agent.run("hi")

    def _read(self, agent: Any, is_async: bool, limit: int = 100, **kwargs: Any) -> List[Any]:
        """Read ``limit`` content events and drop the stream, noting the current span in between."""

        async def read() -> List[Any]:
            events: List[Any] = []
            async for event in agent.arun("hi", **kwargs):
                events.append(event)
                assert trace.get_current_span() is trace.INVALID_SPAN
                if len(events) == limit:
                    break
            return events

        if is_async:
            return asyncio.run(read())
        events: List[Any] = []
        for event in agent.run("hi", **kwargs):
            events.append(event)
            assert trace.get_current_span() is trace.INVALID_SPAN
            if len(events) == limit:
                break
        return events

    @both
    def test_run(self, is_async: bool, spans: Any) -> None:
        assert self._run(self._agent(), is_async).content == "Hello"

        run, model = spans["agno.agent.run.greeter"], spans["fake-model"]
        assert run.status.status_code == model.status.status_code == StatusCode.OK
        assert "Hello" in run.attributes["output"]
        assert model.parent.span_id == run.context.span_id

    @both
    def test_failed_run(self, is_async: bool, spans: Any) -> None:
        assert self._run(self._agent(fails=True), is_async).content == "model is down"

        _assert_failed(spans["agno.agent.run.greeter"], "model is down")
        _assert_failed(spans["fake-model"], "model is down")

    @both
    def test_stream(self, is_async: bool, spans: Any) -> None:
        events = self._read(self._agent(), is_async, stream=True)

        run, model = spans["agno.agent.run.greeter"], spans["fake-model"]
        assert "".join(event.content for event in events if event.event == "RunContent") == "Hello"
        assert run.status.status_code == model.status.status_code == StatusCode.OK
        assert run.attributes["output"] == "Hello"
        assert model.parent.span_id == run.context.span_id

    @both
    def test_stream_set_on_the_agent(self, is_async: bool, spans: Any) -> None:
        """``arun`` of such an agent could not be read: Netra returned a coroutine instead of the stream."""
        assert self._read(self._agent(stream=True), is_async)

        assert spans["agno.agent.run.greeter"].status.status_code == StatusCode.OK
        assert spans["agno.agent.run.greeter"].attributes["output"] == "Hello"

    @both
    def test_failed_stream(self, is_async: bool, spans: Any) -> None:
        self._read(self._agent(fails=True), is_async, stream=True)

        _assert_failed(spans["agno.agent.run.greeter"], "model is down")
        _assert_failed(spans["fake-model"], "model is down")
        assert spans["agno.agent.run.greeter"].attributes["output"] == "Hel"

    @both
    def test_failure_has_the_same_text_with_and_without_streaming_with_content_off(
        self, is_async: bool, spans: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        self._run(self._agent(fails=True), is_async)
        _assert_failed(spans["agno.agent.run.greeter"], "The run failed")

        _EXPORTER.clear()
        self._read(self._agent(fails=True), is_async, stream=True)
        _assert_failed(spans["agno.agent.run.greeter"], "The run failed")

    def test_uninstrument_restores_the_functions_that_handle_failures(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for module, name in agno._RUN_FAILURE_FUNCTIONS:
            try:
                function = getattr(import_module(module), name)
            except (AttributeError, ImportError):
                pytest.skip("This release handles failures elsewhere")
            assert hasattr(function, "__wrapped__")
            monkeypatch.setattr(import_module(module), name, function)  # put back after the test

        def unwrap_failure_functions(module: str, name: str) -> None:
            if (module, name) in agno._RUN_FAILURE_FUNCTIONS:
                unwrap(module, name)

        monkeypatch.setattr(agno, "unwrap", unwrap_failure_functions)
        NetraAgnoInstrumentor()._uninstrument()

        for module, name in agno._RUN_FAILURE_FUNCTIONS:
            assert not hasattr(getattr(import_module(module), name), "__wrapped__")

    @both
    def test_stopped_early(self, is_async: bool, spans: Any) -> None:
        self._read(self._agent(), is_async, limit=1, stream=True)
        gc.collect()

        _assert_cancelled(spans["agno.agent.run.greeter"])
        _assert_cancelled(spans["fake-model"])
        assert spans["agno.agent.run.greeter"].attributes["output"] == "Hel"

    @pytest.mark.parametrize("is_content_on,message", [(True, "not allowed"), (False, "The run failed")])
    @pytest.mark.parametrize("entity", ["agent", "team"])
    @both
    def test_rejected_reply_is_not_the_error(
        self,
        is_async: bool,
        entity: str,
        is_content_on: bool,
        message: str,
        spans: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Agno returns the reply that a check rejected, where it otherwise has the error text."""
        from agno.exceptions import OutputCheckError
        from agno.team import Team

        def reject(run_output: Any) -> None:
            raise OutputCheckError("not allowed")

        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(is_content_on).lower())
        runner = self._agent(post_hooks=[reject])
        if entity == "team":
            runner = Team(members=[self._agent()], name="greeter", model=runner.model, post_hooks=[reject])
        assert self._run(runner, is_async).content == "Hello"

        _assert_failed(spans[f"agno.{entity}.run.greeter"], message)
        exported = str([span.to_json() for span in _EXPORTER.get_finished_spans()])
        assert ("Hello" in exported) is is_content_on


def _event(name: str, content: Any = None) -> Any:
    return SimpleNamespace(event=name, content=content)


@pytest.mark.parametrize(
    "last_event,outcome",
    [
        (_event("RunCompleted", "Hello"), (StatusCode.OK, None)),
        (_event("RunPaused"), (StatusCode.OK, None)),
        (_event("RunCancelled"), (StatusCode.UNSET, True)),
        (_event("RunError"), (StatusCode.ERROR, None)),
    ],
    ids=lambda value: getattr(value, "event", ""),
)
def test_last_event_decides_the_outcome(last_event: Any, outcome: Any, spans: Any) -> None:
    events = [_event("RunContent", "Hello"), last_event]
    wrapper = agent_run_wrapper(_PROVIDER.get_tracer("test"))
    agent = SimpleNamespace(name="greeter")

    assert list(wrapper(lambda **kwargs: iter(events), agent, (), {"stream": True})) == events

    span = spans["agno.agent.run.greeter"]
    assert (span.status.status_code, span.attributes.get("netra.entity.cancelled")) == outcome


def test_stream_left_after_a_pause_is_complete(spans: Any) -> None:
    """A run that waits for the application, such as for a confirmation, has nothing more to send."""
    events = [_event("RunContent", "Hel"), _event("RunPaused"), _event("RunContent", "unread")]
    wrapper = agent_run_wrapper(_PROVIDER.get_tracer("test"))
    stream = wrapper(lambda **kwargs: iter(events), SimpleNamespace(name="greeter"), (), {"stream": True})
    next(stream), next(stream)
    stream.close()

    assert spans["agno.agent.run.greeter"].status.status_code == StatusCode.OK


def test_failed_workflow_result_is_not_recorded_with_content_off(spans: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    result = SimpleNamespace(content="Hello", status="ERROR")
    wrapper = workflow_run_wrapper(_PROVIDER.get_tracer("test"))

    assert wrapper(lambda **kwargs: result, SimpleNamespace(name="greeter"), (), {}) is result
    _assert_failed(spans["agno.workflow.run.greeter"], "The run failed")


def test_failed_result_of_a_release_that_has_the_reason_in_its_content(spans: Any) -> None:
    result = SimpleNamespace(content="model is down", status="ERROR")
    wrapper = agent_run_wrapper(_PROVIDER.get_tracer("test"))

    assert wrapper(lambda **kwargs: result, SimpleNamespace(name="greeter"), (), {}) is result
    _assert_failed(spans["agno.agent.run.greeter"], "model is down")


def test_cancelled_result(spans: Any) -> None:
    result = SimpleNamespace(content="Hel", status="CANCELLED")
    wrapper = agent_run_wrapper(_PROVIDER.get_tracer("test"))

    assert wrapper(lambda **kwargs: result, SimpleNamespace(name="greeter"), (), {}) is result
    _assert_cancelled(spans["agno.agent.run.greeter"])


def test_cancelled_tool(spans: Any) -> None:
    async def execute() -> None:
        raise asyncio.CancelledError()

    tool = SimpleNamespace(function=SimpleNamespace(name="get_weather", description=None), arguments={}, call_id="c1")
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(tool_aexecute_wrapper(_PROVIDER.get_tracer("test"))(execute, tool, (), {}))

    _assert_cancelled(spans["get_weather"])
