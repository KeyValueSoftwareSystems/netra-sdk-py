"""
Span lifecycle tests for the Netra decorators when the decorated callable does not return normally.

Covers audit finding H-20: ``asyncio.CancelledError``, ``KeyboardInterrupt``,
``SystemExit`` and ``GeneratorExit`` are ``BaseException``s, and used to skip
``span.end()``, so the span (and, for a root span, the whole trace) was never
exported. Also covers two related bugs found while verifying it: the entity
stack frame leaked on every failure, and failed spans were exported with
status UNSET instead of ERROR.
"""

import asyncio
import gc
import threading
from typing import Any, AsyncIterator, Callable, Iterator, List, Optional

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import netra.decorators as decorators_module
from netra.decorators import task, workflow
from netra.processors.root_span_processor import RootSpanProcessor
from netra.session_manager import SessionManager

CANCELLED_ATTR = "netra.entity.cancelled"
ERROR_ATTR = "netra.entity.error"


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """Route decorator spans through a private provider with the root-span processor."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(RootSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(decorators_module.trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    yield exporter
    provider.shutdown()


def _run_in_thread(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` on a fresh thread so context left behind cannot leak into other tests."""
    box: List[Any] = []
    thread = threading.Thread(target=lambda: box.append(fn()))
    thread.start()
    thread.join()
    return box[0]


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, [s.name for s in spans]
    return spans[0]


def _assert_no_leaked_state() -> None:
    assert SessionManager.get_stack_info() == {"workflows": [], "tasks": [], "agents": [], "spans": []}


class TestSyncFunctionWrapper:
    @pytest.mark.parametrize("exc", [ValueError("boom"), KeyboardInterrupt(), SystemExit(2)])
    def test_failure_ends_span_with_error_status(self, exporter: InMemorySpanExporter, exc: BaseException) -> None:
        @task(name="failing")
        def failing() -> None:
            raise exc

        def run() -> None:
            with pytest.raises(type(exc)):
                failing()
            _assert_no_leaked_state()

        _run_in_thread(run)

        span = _only_span(exporter)
        assert span.status.status_code == StatusCode.ERROR
        assert any(event.name == "exception" for event in span.events)
        assert CANCELLED_ATTR not in span.attributes

    @pytest.mark.parametrize("code", [0, None])
    def test_successful_system_exit_is_not_an_error(self, exporter: InMemorySpanExporter, code: Any) -> None:
        @task(name="exits")
        def exits() -> None:
            raise SystemExit(code)

        def run() -> None:
            with pytest.raises(SystemExit):
                exits()
            _assert_no_leaked_state()

        _run_in_thread(run)

        span = _only_span(exporter)
        assert span.status.status_code == StatusCode.UNSET
        assert ERROR_ATTR not in span.attributes

    def test_exception_propagates_unchanged(self, exporter: InMemorySpanExporter) -> None:
        original = RuntimeError("original")

        @task(name="raises")
        def raises() -> None:
            raise original

        def run() -> BaseException:
            try:
                raises()
            except RuntimeError as e:
                return e
            raise AssertionError("expected RuntimeError")

        assert _run_in_thread(run) is original

    def test_repeated_failures_do_not_leak_entity_frames(self, exporter: InMemorySpanExporter) -> None:
        @task(name="bad")
        def bad() -> None:
            raise ValueError("bad")

        @task(name="good")
        def good() -> str:
            return "ok"

        def run() -> None:
            for _ in range(4):
                with pytest.raises(ValueError):
                    bad()
            _assert_no_leaked_state()
            good()

        _run_in_thread(run)

        good_span = [s for s in exporter.get_finished_spans() if s.name == "good"][0]
        assert good_span.attributes.get("netra.task.name") in (None, "good")

    def test_root_span_registry_does_not_grow(self, exporter: InMemorySpanExporter) -> None:
        @workflow(name="root")
        def root() -> None:
            raise KeyboardInterrupt

        before = len(RootSpanProcessor._root_spans)

        def run() -> None:
            for _ in range(3):
                with pytest.raises(KeyboardInterrupt):
                    root()

        _run_in_thread(run)

        assert len(exporter.get_finished_spans()) == 3
        assert len(RootSpanProcessor._root_spans) == before


class TestAsyncFunctionWrapper:
    def test_cancelled_workflow_exports_its_span(self, exporter: InMemorySpanExporter) -> None:
        started = asyncio.Event

        @workflow(name="cancelled")
        async def long_running(ready: asyncio.Event) -> None:
            ready.set()
            await asyncio.sleep(60)

        async def main() -> None:
            ready = started()
            job = asyncio.create_task(long_running(ready))
            await ready.wait()
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
            _assert_no_leaked_state()

        before = len(RootSpanProcessor._root_spans)
        _run_in_thread(lambda: asyncio.run(main()))

        span = _only_span(exporter)
        assert span.attributes.get(CANCELLED_ATTR) is True
        assert span.status.status_code == StatusCode.UNSET
        assert len(RootSpanProcessor._root_spans) == before

    @pytest.mark.parametrize("exc", [ValueError("boom"), KeyboardInterrupt(), SystemExit(1)])
    def test_failure_ends_span_with_error_status(self, exporter: InMemorySpanExporter, exc: BaseException) -> None:
        @task(name="failing")
        async def failing() -> None:
            raise exc

        async def main() -> None:
            with pytest.raises(type(exc)):
                await failing()
            _assert_no_leaked_state()

        _run_in_thread(lambda: asyncio.run(main()))

        span = _only_span(exporter)
        assert span.status.status_code == StatusCode.ERROR
        assert any(event.name == "exception" for event in span.events)


class TestGeneratorWrappers:
    def test_sync_generator_failure_sets_error_status(self, exporter: InMemorySpanExporter) -> None:
        @task(name="gen")
        def gen() -> Iterator[int]:
            yield 1
            raise ValueError("mid-stream")

        def run() -> None:
            with pytest.raises(ValueError):
                list(gen())
            _assert_no_leaked_state()

        _run_in_thread(run)

        span = _only_span(exporter)
        assert span.status.status_code == StatusCode.ERROR

    def test_sync_generator_early_close_marks_cancelled(self, exporter: InMemorySpanExporter) -> None:
        @task(name="gen")
        def gen() -> Iterator[int]:
            yield 1
            yield 2

        def run() -> None:
            stream = gen()
            next(stream)
            stream.close()
            _assert_no_leaked_state()

        _run_in_thread(run)

        span = _only_span(exporter)
        assert span.attributes.get(CANCELLED_ATTR) is True
        assert span.status.status_code == StatusCode.UNSET

    def test_async_generator_failure_sets_error_status(self, exporter: InMemorySpanExporter) -> None:
        @task(name="agen")
        async def agen() -> Any:
            yield 1
            raise ValueError("mid-stream")

        async def main() -> None:
            with pytest.raises(ValueError):
                async for _ in agen():
                    pass

        _run_in_thread(lambda: asyncio.run(main()))

        span = _only_span(exporter)
        assert span.status.status_code == StatusCode.ERROR


class _Body:
    """Builds one decorated callable per kind, whose body raises ``exc`` part-way through."""

    KINDS = ["function", "async-function", "generator", "async-generator", "sync-stream", "async-stream"]
    STREAMING_KINDS = KINDS[2:]

    @staticmethod
    def items(exc: Optional[BaseException]) -> Iterator[str]:
        yield "1"
        if exc is not None:
            raise exc
        yield "2"

    @staticmethod
    async def aitems(exc: Optional[BaseException]) -> AsyncIterator[str]:
        yield "1"
        if exc is not None:
            raise exc
        yield "2"

    @classmethod
    def _response(cls, body: Any) -> Any:
        responses = pytest.importorskip("starlette.responses")
        response = responses.StreamingResponse(iter(()))
        response.body_iterator = body
        return response

    @classmethod
    async def start(cls, kind: str, exc: Optional[BaseException]) -> Any:
        """Call the decorated callable; returns the iterable for the streaming kinds."""

        @task(name="work")
        def function() -> str:
            if exc is not None:
                raise exc
            return "done"

        @task(name="work")
        async def async_function() -> str:
            return function.__wrapped__()  # type: ignore[attr-defined,no-any-return]

        @task(name="work")
        def generator() -> Iterator[str]:
            yield from cls.items(exc)

        @task(name="work")
        async def async_generator() -> AsyncIterator[str]:
            async for item in cls.aitems(exc):
                yield item

        @task(name="work")
        def sync_stream() -> Any:
            return cls._response(cls.items(exc))

        @task(name="work")
        async def async_stream() -> Any:
            return cls._response(cls.aitems(exc))

        if kind == "function":
            return function()
        if kind == "async-function":
            return await async_function()
        if kind == "generator":
            return generator()
        if kind == "async-generator":
            return async_generator()
        if kind == "sync-stream":
            return sync_stream().body_iterator
        return (await async_stream()).body_iterator

    @classmethod
    async def run(cls, kind: str, exc: Optional[BaseException]) -> None:
        """Call the decorated callable and read a streaming result to the end."""
        result = await cls.start(kind, exc)
        if kind in ("generator", "sync-stream"):
            for _ in result:
                pass
        elif kind in ("async-generator", "async-stream"):
            async for _ in result:
                pass


def _start_unrelated_span(exporter: InMemorySpanExporter) -> None:
    """Start a span on this thread, as the application's next piece of work would."""

    @task(name="next")
    def next_task() -> None:
        pass

    next_task()


def _finished(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    matches = [span for span in exporter.get_finished_spans() if span.name == name]
    assert len(matches) == 1, [span.name for span in exporter.get_finished_spans()]
    return matches[0]


@pytest.mark.parametrize("kind", _Body.KINDS)
class TestOutcomeForEveryKind:
    """Every way a decorated callable can end, for every kind of callable."""

    @staticmethod
    def _run(exporter: InMemorySpanExporter, kind: str, exc: Optional[BaseException]) -> ReadableSpan:
        async def main() -> None:
            if exc is None:
                await _Body.run(kind, None)
            else:
                with pytest.raises(type(exc)) as raised:
                    await _Body.run(kind, exc)
                assert raised.value is exc
            _assert_no_leaked_state()
            _start_unrelated_span(exporter)

        _run_in_thread(lambda: asyncio.run(main()))

        assert _finished(exporter, "next").parent is None
        return _finished(exporter, "work")

    def test_returning_leaves_the_status_unset(self, exporter: InMemorySpanExporter, kind: str) -> None:
        span = self._run(exporter, kind, None)

        assert span.status.status_code == StatusCode.UNSET
        assert not span.events
        assert ERROR_ATTR not in span.attributes
        assert CANCELLED_ATTR not in span.attributes

    @pytest.mark.parametrize("exc", [ValueError("boom"), KeyboardInterrupt("stop"), SystemExit(1)], ids=repr)
    def test_raising_is_an_error(self, exporter: InMemorySpanExporter, kind: str, exc: BaseException) -> None:
        span = self._run(exporter, kind, exc)

        assert span.status.status_code == StatusCode.ERROR
        assert [event.name for event in span.events] == ["exception"]
        assert span.attributes[ERROR_ATTR] == str(exc)
        assert CANCELLED_ATTR not in span.attributes

    def test_cancellation_is_not_an_error(self, exporter: InMemorySpanExporter, kind: str) -> None:
        span = self._run(exporter, kind, asyncio.CancelledError())

        assert span.status.status_code == StatusCode.UNSET
        assert not span.events
        assert span.attributes[CANCELLED_ATTR] is True

    def test_a_successful_exit_records_nothing_extra(self, exporter: InMemorySpanExporter, kind: str) -> None:
        span = self._run(exporter, kind, SystemExit(0))

        assert span.status.status_code == StatusCode.UNSET
        assert not span.events
        assert ERROR_ATTR not in span.attributes
        assert CANCELLED_ATTR not in span.attributes


@pytest.mark.parametrize("kind", _Body.STREAMING_KINDS)
class TestReaderStopsEarly:
    def test_a_break_marks_the_span_cancelled_and_leaves_no_parent_behind(
        self, exporter: InMemorySpanExporter, kind: str
    ) -> None:
        async def main() -> None:
            stream = await _Body.start(kind, None)
            if kind in ("generator", "sync-stream"):
                for _ in stream:
                    break
            else:
                async for _ in stream:
                    break
            del stream
            _start_unrelated_span(exporter)
            gc.collect()
            await asyncio.sleep(0.01)  # asyncio closes an abandoned async generator from a task of its own
            _assert_no_leaked_state()

        _run_in_thread(lambda: asyncio.run(main()))

        next_span = _finished(exporter, "next")
        assert next_span.parent is None
        span = _finished(exporter, "work")
        assert span.status.status_code == StatusCode.UNSET
        assert not span.events
        assert span.attributes[CANCELLED_ATTR] is True


def test_a_span_kept_open_across_yields_stays_the_parent_inside_the_generator(exporter: InMemorySpanExporter) -> None:
    @task(name="child")
    def child() -> None:
        pass

    @task(name="gen")
    def gen() -> Iterator[int]:
        with decorators_module.trace.get_tracer("app").start_as_current_span("inner"):
            yield 1
            child()
            yield 2

    _run_in_thread(lambda: list(gen()))

    inner = _finished(exporter, "inner")
    assert inner.parent.span_id == _finished(exporter, "gen").context.span_id
    assert _finished(exporter, "child").parent.span_id == inner.context.span_id
