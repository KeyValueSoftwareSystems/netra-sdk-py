"""A failing DSPy call raises its own error, and its span records it.

Netra used to log the error and return ``None`` instead.
"""

import asyncio
import socket
from typing import Any, Callable, Dict, Iterator, Type

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries.dspy import NetraDSPyInstrumentor, wrappers

SYNC_WRAPPERS = [
    wrappers.LMCallWrapper,
    wrappers.PredictForwardWrapper,
    wrappers.ModuleForwardWrapper,
    wrappers.ModuleForwardSyncWrapper,
    wrappers.RetrieverForwardWrapper,
    wrappers.EmbedderCallWrapper,
    wrappers.ToolCallWrapper,
]
ASYNC_WRAPPERS = [wrappers.LMAsyncCallWrapper, wrappers.ModuleAsyncCallWrapper, wrappers.ToolAsyncCallWrapper]


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def provider(exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


@pytest.fixture(autouse=True)
def loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every connection that leaves this machine."""
    resolve = socket.getaddrinfo

    def resolve_loopback(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in ("127.0.0.1", "localhost"):
            raise AssertionError(f"test tried to reach {host}")
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve_loopback)


def _instance() -> Any:
    return type("Thing", (), {"name": "thing", "model": "openai/gpt-4o", "kwargs": {}})()


def _call(wrapper: Any, call: Callable[[], Any]) -> Any:
    """Make a call through a wrapper, async if the wrapper is."""
    if type(wrapper) in SYNC_WRAPPERS:
        return wrapper(lambda **kwargs: call(), _instance(), (), {"question": "why"})

    async def acall(**kwargs: Any) -> Any:
        return call()

    return asyncio.run(wrapper(acall, _instance(), (), {"question": "why"}))


def _assert_failed(span: Any, error_type: str, message: str) -> None:
    assert span.status.status_code == StatusCode.ERROR
    events = [event.attributes for event in span.events if event.name == "exception"]
    assert [(e["exception.type"], e["exception.message"]) for e in events] == [(error_type, message)]


@pytest.mark.parametrize("wrapper_class", SYNC_WRAPPERS + ASYNC_WRAPPERS)
def test_original_error_is_raised_and_recorded_once(
    provider: TracerProvider, exporter: InMemorySpanExporter, wrapper_class: Type[Any]
) -> None:
    error = ConnectionError("service is down")

    def fail() -> Any:
        raise error

    with pytest.raises(ConnectionError) as raised:
        _call(wrapper_class(provider.get_tracer("test")), fail)

    assert raised.value is error
    (span,) = exporter.get_finished_spans()
    _assert_failed(span, "ConnectionError", "service is down")


@pytest.mark.parametrize("wrapper_class", ASYNC_WRAPPERS)
def test_cancelled_call_is_not_an_error(
    provider: TracerProvider, exporter: InMemorySpanExporter, wrapper_class: Type[Any]
) -> None:
    def cancel() -> Any:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        _call(wrapper_class(provider.get_tracer("test")), cancel)

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True


@pytest.mark.parametrize("wrapper_class", SYNC_WRAPPERS + ASYNC_WRAPPERS)
def test_recording_failure_does_not_change_the_result(
    provider: TracerProvider,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    wrapper_class: Type[Any],
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("telemetry bug")

    for name in ("safe_json_dumps", "get_input_value_from_method", "convert_to_dict", "bind_arguments"):
        monkeypatch.setattr(wrappers, name, fail)
    result = {"answer": "42"}
    calls = []

    def answer() -> Any:
        calls.append(1)
        return result

    assert _call(wrapper_class(provider.get_tracer("test")), answer) is result
    assert calls == [1]
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code == StatusCode.OK
    assert span.events == ()


@pytest.mark.parametrize("wrapper_class", SYNC_WRAPPERS + ASYNC_WRAPPERS)
def test_content_off(
    provider: TracerProvider,
    exporter: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    wrapper_class: Type[Any],
) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    def fail() -> Any:
        raise ConnectionError("service is down")

    _call(wrapper_class(provider.get_tracer("test")), lambda: {"answer": "ZEBRA-7731"})
    with pytest.raises(ConnectionError):
        _call(wrapper_class(provider.get_tracer("test")), fail)

    recorded = str([dict(span.attributes or {}) for span in exporter.get_finished_spans()])
    assert "dspy" in recorded
    assert "why" not in recorded
    assert "ZEBRA-7731" not in recorded


def test_module_is_traced_again_after_it_failed(provider: TracerProvider, exporter: InMemorySpanExporter) -> None:
    wrapper = wrappers.ModuleForwardWrapper(provider.get_tracer("test"))
    instance = _instance()

    def fail() -> Any:
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        wrapper(fail, instance, (), {})
    assert wrapper(lambda: "ok", instance, (), {}) == "ok"

    assert [span.status.status_code for span in exporter.get_finished_spans()] == [StatusCode.ERROR, StatusCode.OK]


class TestInstalledDSPy:
    """The same, through the installed library."""

    @pytest.fixture(scope="class")
    def shared(self) -> Iterator[Dict[str, Any]]:
        """Instrument once: uninstrumenting DSPy does not remove every wrapper."""
        dspy = pytest.importorskip("dspy")
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        NetraDSPyInstrumentor()._instrument(tracer_provider=provider)
        yield {"dspy": dspy, "exporter": exporter}

    @pytest.fixture
    def dspy(self, shared: Dict[str, Any]) -> Any:
        shared["exporter"].clear()
        return shared["dspy"]

    @staticmethod
    def _spans(shared: Dict[str, Any]) -> Dict[str, Any]:
        return {span.name: span for span in shared["exporter"].get_finished_spans()}

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_lm_fails(self, dspy: Any, shared: Dict[str, Any], is_async: bool) -> None:
        # Nothing listens on this port
        lm = dspy.LM("openai/gpt-4o", api_key="fake", api_base="http://127.0.0.1:9/v1", cache=False, num_retries=0)

        with pytest.raises(Exception) as raised:
            asyncio.run(lm.acall("hi")) if is_async else lm("hi")

        assert not isinstance(raised.value, AssertionError)
        span = self._spans(shared)["DSPy.LM.acall" if is_async else "DSPy.LM.__call__"]
        assert span.status.status_code == StatusCode.ERROR
        assert [e.attributes["exception.message"] for e in span.events if e.name == "exception"] == [str(raised.value)]

    def test_async_module_fails(self, dspy: Any, shared: Dict[str, Any]) -> None:
        class Broken(dspy.Module):  # type: ignore[misc, name-defined]
            async def aforward(self, question: str) -> Any:
                raise ValueError("bad module")

        with pytest.raises(ValueError, match="bad module"):
            asyncio.run(Broken().acall(question="why"))

        _assert_failed(self._spans(shared)["DSPy.Broken.acall"], "ValueError", "bad module")

    def test_retriever_fails(self, dspy: Any, shared: Dict[str, Any]) -> None:
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise ConnectionError("index is down")

        with dspy.context(rm=fail), pytest.raises(ConnectionError, match="index is down"):
            dspy.Retrieve(k=1)("why")

        _assert_failed(self._spans(shared)["DSPy.Retrieve.forward"], "ConnectionError", "index is down")

    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    def test_tool_fails(self, dspy: Any, shared: Dict[str, Any], is_async: bool) -> None:
        def search(query: str) -> str:
            raise LookupError("no such page")

        tool = dspy.Tool(search)

        with pytest.raises(LookupError, match="no such page"):
            asyncio.run(tool.acall(query="q")) if is_async else tool(query="q")

        _assert_failed(self._spans(shared)["DSPy.Tool.search"], "LookupError", "no such page")
