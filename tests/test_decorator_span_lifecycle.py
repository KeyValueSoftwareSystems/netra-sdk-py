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
import contextlib
import gc
import json
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Callable, Iterator, List, Optional

import pytest
from opentelemetry.instrumentation.utils import is_instrumentation_enabled, suppress_instrumentation
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import netra.decorators as decorators_module
import netra.session_manager as session_manager_module
from netra.decorators import task, workflow
from netra.processors.root_span_processor import RootSpanProcessor
from netra.processors.session_span_processor import SessionSpanProcessor
from netra.prompts.context import use_prompt
from netra.session_manager import SessionManager
from netra.span_wrapper import SpanWrapper

CANCELLED_ATTR = "netra.entity.cancelled"
ERROR_ATTR = "netra.entity.error"


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    """Route decorator spans through a private provider with the root-span processor."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(RootSpanProcessor())
    provider.add_span_processor(SessionSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(decorators_module.trace, "get_tracer", lambda name, *a, **k: provider.get_tracer(name))
    yield exporter
    provider.shutdown()


def _run_in_thread(fn: Callable[[], Any]) -> Any:
    """Run ``fn`` on a fresh thread so context left behind cannot leak into other tests."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn).result()


def _only_span(exporter: InMemorySpanExporter) -> ReadableSpan:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1, [s.name for s in spans]
    return spans[0]


def _assert_no_leaked_state() -> None:
    assert SessionManager.get_stack_info() == {"workflows": [], "tasks": [], "agents": [], "spans": []}


def _assert_no_registered_spans() -> None:
    assert session_manager_module._active_spans_var.get() == ()
    assert session_manager_module._spans_by_name_var.get() == {}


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


def _span(name: str) -> Any:
    """Record a child span, as an instrumented call in the generator body would."""
    return decorators_module.trace.get_tracer("app").start_as_current_span(name)


def _record(name: str) -> None:
    with _span(name):
        pass


class _HeldOpen:
    """Decorated generators whose body holds spans open across every ``yield``."""

    KINDS = ["generator", "method", "function", "async-function", "netra-span", "async-generator", "async-stream"]

    @staticmethod
    def items(open_span: Callable[[str], Any] = _span) -> Iterator[int]:
        try:
            with open_span("llm"):
                yield 1
                yield 2
        finally:
            _record("cleanup")

    @staticmethod
    async def aitems() -> AsyncIterator[int]:
        try:
            with _span("llm"):
                yield 1
                yield 2
        finally:
            await asyncio.sleep(0)
            _record("cleanup")

    @classmethod
    async def start(cls, kind: str) -> Any:
        @workflow(name="work")
        def generator() -> Iterator[int]:
            yield from cls.items()

        @workflow(name="work")
        def netra_span() -> Iterator[int]:
            yield from cls.items(SpanWrapper)

        class Worker:
            def run(self) -> Iterator[int]:
                yield from cls.items()

        @workflow(name="work")
        def function() -> Any:
            return cls.items()

        @workflow(name="work")
        async def async_function() -> Any:
            return cls.items()

        @workflow(name="work")
        async def async_generator() -> AsyncIterator[int]:
            async with contextlib.aclosing(cls.aitems()) as items:
                async for item in items:
                    yield item

        @workflow(name="work")
        async def async_stream() -> Any:
            return _Body._response(cls.aitems())

        if kind == "async-function":
            return await async_function()
        if kind == "async-stream":
            return (await async_stream()).body_iterator
        if kind == "method":
            method = decorators_module._create_function_wrapper(Worker.run, "workflow", "work")
            return method(Worker())
        starters = {"generator": generator, "netra-span": netra_span, "function": function}
        return starters.get(kind, async_generator)()


async def _stop(stream: Any, how: str) -> None:
    """Read one item of ``stream`` and stop."""
    is_async = hasattr(stream, "__aiter__")
    await anext(stream) if is_async else next(stream)
    if how == "close":
        await stream.aclose() if is_async else stream.close()
    elif how == "throw":
        with pytest.raises(ValueError):
            await stream.athrow(ValueError("stop")) if is_async else stream.throw(ValueError("stop"))


@pytest.mark.parametrize("kind", _HeldOpen.KINDS)
class TestStoppingWhileTheBodyHoldsASpanOpen:
    @pytest.mark.parametrize("how", ["close", "throw", "discard"])
    def test_the_body_is_closed_before_its_span_ends_and_nothing_is_left_behind(
        self, exporter: InMemorySpanExporter, kind: str, how: str
    ) -> None:
        async def main() -> None:
            await _stop(await _HeldOpen.start(kind), how)
            _start_unrelated_span(exporter)
            _assert_no_leaked_state()
            await asyncio.sleep(0.01)  # asyncio closes a discarded async generator from a task of its own
            _assert_no_registered_spans()

        _run_in_thread(lambda: asyncio.run(main()))

        work, llm, cleanup = (_finished(exporter, name) for name in ("work", "llm", "cleanup"))
        assert _finished(exporter, "next").parent is None
        assert llm.parent.span_id == work.context.span_id
        assert llm.end_time <= work.end_time
        assert cleanup.end_time <= work.end_time
        if not (how == "discard" and kind.startswith("async-") and kind != "async-function"):
            # OpenTelemetry can't restore the context of a span held open in a task other than its own.
            assert cleanup.parent.span_id == work.context.span_id

    def test_reading_to_the_end_keeps_the_same_trace_shape(self, exporter: InMemorySpanExporter, kind: str) -> None:
        async def main() -> List[int]:
            stream = await _HeldOpen.start(kind)
            return [item async for item in stream] if hasattr(stream, "__aiter__") else list(stream)

        assert _run_in_thread(lambda: asyncio.run(main())) == [1, 2]

        work = _finished(exporter, "work")
        assert work.parent is None
        assert CANCELLED_ATTR not in work.attributes
        for name in ("llm", "cleanup"):
            assert _finished(exporter, name).parent.span_id == work.context.span_id


@pytest.mark.parametrize("kind", ["generator", "method", "function", "async-function", "netra-span"])
def test_an_error_in_the_reader_closes_the_body(exporter: InMemorySpanExporter, kind: str) -> None:
    async def main() -> None:
        stream = await _HeldOpen.start(kind)
        with pytest.raises(KeyError):
            for _ in stream:
                raise KeyError("reader")
        del stream
        _start_unrelated_span(exporter)
        _assert_no_leaked_state()

    _run_in_thread(lambda: asyncio.run(main()))

    assert _finished(exporter, "next").parent is None
    assert _finished(exporter, "work").attributes[CANCELLED_ATTR] is True


def test_an_error_raised_while_closing_reaches_the_caller_and_is_recorded(exporter: InMemorySpanExporter) -> None:
    @task(name="work")
    def work() -> Iterator[int]:
        try:
            yield 1
        finally:
            raise ValueError("cleanup failed")

    def run() -> None:
        stream = work()
        next(stream)
        with pytest.raises(ValueError, match="cleanup failed"):
            stream.close()

    _run_in_thread(run)

    assert _finished(exporter, "work").status.status_code == StatusCode.ERROR


def test_breaking_out_of_async_generators_leaves_no_registered_spans(exporter: InMemorySpanExporter) -> None:
    @task(name="work")
    async def work() -> AsyncIterator[int]:
        yield 1
        yield 2

    async def main() -> int:
        for _ in range(200):
            async for _ in work():
                break
        return len(session_manager_module._active_spans_var.get())

    assert _run_in_thread(lambda: asyncio.run(main())) == 0
    assert len(exporter.get_finished_spans()) == 200


class TestSessionIdsInGenerators:
    """The body sees the ids the reader sets, keeps its own, and the last change wins."""

    SESSION = "netra.session_id"

    @staticmethod
    def _read(body: Callable[[], Any], between: Callable[[int], None], before: Callable[[], None]) -> None:
        """Create the generator, run ``before``, then read it, running ``between`` after each item."""

        async def collect_async(stream: Any) -> None:
            index = 0
            async for _ in stream:
                index += 1
                between(index)

        def run() -> Any:
            stream = body()
            before()
            if hasattr(stream, "__aiter__"):
                asyncio.run(collect_async(stream))
            else:
                for index, _ in enumerate(stream, start=1):
                    between(index)

        _run_in_thread(run)

    @staticmethod
    def _body(kind: str) -> Callable[[], Any]:
        @task(name="work")
        def generator() -> Iterator[int]:
            _record("step1")
            yield 1
            _record("step2")
            yield 2
            _record("step3")

        @task(name="work")
        async def async_generator() -> AsyncIterator[int]:
            for item in generator.__wrapped__():  # type: ignore[attr-defined]
                yield item

        @task(name="work")
        def function() -> Any:
            return generator.__wrapped__()  # type: ignore[attr-defined]

        return {"generator": generator, "async-generator": async_generator, "function": function}[kind]

    def _ids(self, exporter: InMemorySpanExporter, *names: str) -> List[Optional[str]]:
        return [_finished(exporter, name).attributes.get(self.SESSION) for name in names]

    @pytest.mark.parametrize("kind", ["generator", "async-generator", "function"])
    def test_ids_the_reader_sets_reach_the_body(self, exporter: InMemorySpanExporter, kind: str) -> None:
        self._read(
            self._body(kind),
            between=lambda item: SessionManager.set_session_context("session_id", f"S{item}"),
            before=lambda: SessionManager.set_session_context("session_id", "S0"),
        )

        assert self._ids(exporter, "step1", "step2", "step3") == ["S0", "S1", "S2"]

    def test_a_scope_around_the_loop_applies_to_the_body(self, exporter: InMemorySpanExporter) -> None:
        body = self._body("generator")

        def run() -> None:
            stream = body()
            with SessionManager.session_scope(session_id="S1", user_id="U1"):
                next(stream)
            next(stream)

        _run_in_thread(run)

        assert self._ids(exporter, "step1", "step2") == ["S1", None]
        assert _finished(exporter, "step1").attributes["netra.user_id"] == "U1"

    def test_ids_the_body_sets_last_and_stay_out_of_the_reader(self, exporter: InMemorySpanExporter) -> None:
        @task(name="work")
        def work() -> Iterator[int]:
            SessionManager.set_session_context("session_id", "BODY")
            yield 1
            _record("step2")
            yield 2
            _record("step3")

        def between(item: int) -> None:
            _record(f"between{item}")
            if item == 2:
                SessionManager.set_session_context("session_id", "READER")

        self._read(work, between=between, before=lambda: SessionManager.set_session_context("user_id", "U1"))

        assert self._ids(exporter, "step2", "between1", "between2", "step3") == ["BODY", None, None, "READER"]
        assert _finished(exporter, "step3").attributes["netra.user_id"] == "U1"

    def test_ids_from_the_call_survive_a_read_in_a_context_without_them(self, exporter: InMemorySpanExporter) -> None:
        body = self._body("generator")

        def create() -> Any:
            with SessionManager.session_scope(session_id="S1"):
                return body()

        stream = _run_in_thread(create)
        _run_in_thread(lambda: list(stream))

        assert self._ids(exporter, "step1", "step3", "work") == ["S1", "S1", "S1"]


class TestReaderContextInGenerators:
    """Everything the reader puts in the OpenTelemetry context reaches the body, by the same rule as ids."""

    PROMPT_ATTR = "netra.prompt.identity"

    @staticmethod
    def _prompt(prompt_id: str) -> Any:
        return use_prompt({"promptId": prompt_id, "versionNumber": 1})

    def _prompt_ids(self, exporter: InMemorySpanExporter, *names: str) -> List[Optional[str]]:
        recorded = [_finished(exporter, name).attributes.get(self.PROMPT_ATTR) for name in names]
        return [json.loads(value)[0]["id"] if value else None for value in recorded]

    @pytest.mark.parametrize("kind", ["generator", "async-generator", "function"])
    def test_a_prompt_around_the_loop_tags_the_spans_of_the_body(
        self, exporter: InMemorySpanExporter, kind: str
    ) -> None:
        stream = _run_in_thread(TestSessionIdsInGenerators._body(kind)) if kind != "async-generator" else None

        async def main() -> None:
            source = stream if stream is not None else TestSessionIdsInGenerators._body(kind)()
            with self._prompt("around"):
                if hasattr(source, "__aiter__"):
                    async for _ in source:
                        pass
                else:
                    list(source)

        _run_in_thread(lambda: asyncio.run(main()))

        assert self._prompt_ids(exporter, "step1", "step2", "step3") == ["around"] * 3

    def test_a_prompt_set_between_items_applies_until_the_reader_leaves_it(
        self, exporter: InMemorySpanExporter
    ) -> None:
        def run() -> None:
            stream = TestSessionIdsInGenerators._body("generator")()
            next(stream)
            with self._prompt("between"):
                next(stream)
            next(stream, None)

        _run_in_thread(run)

        assert self._prompt_ids(exporter, "step1", "step2", "step3") == [None, "between", None]

    def test_a_prompt_the_body_opened_outlasts_an_unchanged_reader(self, exporter: InMemorySpanExporter) -> None:
        @task(name="work")
        def work() -> Iterator[int]:
            with self._prompt("body"):
                yield 1
                _record("step2")
                yield 2
                _record("step3")

        def run() -> None:
            stream = work()
            with self._prompt("reader"):
                next(stream)
                _record("reader-span")
                next(stream)
                with self._prompt("reader-later"):
                    next(stream, None)

        _run_in_thread(run)

        names = ("step2", "reader-span", "step3")
        assert self._prompt_ids(exporter, *names) == ["body", "reader", "reader-later"]

    @pytest.mark.parametrize("kind", ["generator", "async-generator", "function"])
    def test_suppression_by_the_reader_is_honoured_in_the_body(self, exporter: InMemorySpanExporter, kind: str) -> None:
        seen: List[bool] = []

        def body() -> Iterator[int]:
            for item in range(3):
                seen.append(is_instrumentation_enabled())
                yield item

        @task(name="work")
        def generator() -> Iterator[int]:
            yield from body()

        @task(name="work")
        async def async_generator() -> AsyncIterator[int]:
            for item in body():
                yield item

        @task(name="work")
        def function() -> Any:
            return body()

        work = {"generator": generator, "async-generator": async_generator, "function": function}[kind]

        async def read(stream: Any) -> None:
            if hasattr(stream, "__aiter__"):
                await anext(stream)
            else:
                next(stream)

        async def main() -> None:
            stream = work()
            await read(stream)
            with suppress_instrumentation():
                await read(stream)
            await read(stream)

        _run_in_thread(lambda: asyncio.run(main()))

        assert seen == [True, False, True]

    def test_the_span_and_entity_of_the_reader_stay_out_of_the_body(self, exporter: InMemorySpanExporter) -> None:
        stacks: List[Any] = []

        @task(name="work")
        def work() -> Iterator[int]:
            for item in range(2):
                _record(f"step{item}")
                stacks.append(SessionManager.get_stack_info()["workflows"])
                yield item

        @workflow(name="reader")
        def reader() -> None:
            with self._prompt("p"), _span("open"):
                list(stream)

        stream = _run_in_thread(work)
        _run_in_thread(reader)

        work_id = _finished(exporter, "work").context.span_id
        assert [_finished(exporter, f"step{item}").parent.span_id for item in range(2)] == [work_id, work_id]
        assert stacks == [[], []]


def test_a_span_the_body_registered_is_still_found_at_the_next_item(exporter: InMemorySpanExporter) -> None:
    found: List[Any] = []

    @task(name="work")
    def work() -> Iterator[int]:
        with SpanWrapper("inner"):
            yield 1
            found.append(SessionManager.get_current_span())
            SessionManager.set_custom_event("noted", {"at": "second item"})
            yield 2

    def run() -> None:
        registered = [SessionManager.get_current_span() for _ in work()]
        assert registered == [None, None]
        _assert_no_registered_spans()

    _run_in_thread(run)

    assert [span.name for span in found] == ["inner"]


def test_closing_a_stream_whose_body_is_already_being_closed(exporter: InMemorySpanExporter) -> None:
    """At loop shutdown asyncio closes the stream and its body at the same time."""

    async def body() -> AsyncIterator[int]:
        try:
            yield 1
        finally:
            await asyncio.sleep(0)

    async def main() -> None:
        items = body()

        @task(name="work")
        def work() -> Any:
            return items

        stream = work()
        await anext(stream)
        closing = asyncio.ensure_future(items.aclose())  # type: ignore[attr-defined]
        await asyncio.sleep(0)
        await stream.aclose()
        await closing

    _run_in_thread(lambda: asyncio.run(main()))

    assert _only_span(exporter).attributes.get(CANCELLED_ATTR) is True


class _Argument:
    """An argument whose lifetime a test can follow."""


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_an_argument_the_body_is_done_with_is_released(exporter: InMemorySpanExporter, is_async: bool) -> None:
    @task(name="work")
    def generator(argument: Any) -> Iterator[int]:
        yield 1
        del argument
        yield 2

    @task(name="work")
    async def async_generator(argument: Any) -> AsyncIterator[int]:
        yield 1
        del argument
        yield 2

    async def main() -> List[bool]:
        argument = _Argument()
        reference = weakref.ref(argument)
        stream: Any = async_generator(argument) if is_async else generator(argument)
        del argument
        is_alive = []
        for _ in range(2):
            _ = await anext(stream) if is_async else next(stream)
            gc.collect()
            is_alive.append(reference() is not None)
        return is_alive

    assert _run_in_thread(lambda: asyncio.run(main())) == [True, False]


def test_the_parent_is_the_span_active_at_the_call_not_at_the_read(exporter: InMemorySpanExporter) -> None:
    @task(name="work")
    def work() -> Iterator[int]:
        yield 1

    def run() -> None:
        with _span("caller"):
            stream = work()
        with _span("reader"):
            list(stream)

    _run_in_thread(run)

    assert _finished(exporter, "work").parent.span_id == _finished(exporter, "caller").context.span_id


class TestGeneratorProtocol:
    """A decorated generator behaves like the generator it wraps."""

    def test_contextmanager_runs_the_except_block_of_the_body(self, exporter: InMemorySpanExporter) -> None:
        log: List[str] = []

        @contextlib.contextmanager
        @task(name="work")
        def transaction() -> Iterator[str]:
            log.append("begin")
            try:
                yield "connection"
            except ValueError:
                log.append("rollback")
            finally:
                log.append("close")

        def run() -> None:
            with transaction():
                raise ValueError("query failed")

        _run_in_thread(run)

        assert log == ["begin", "rollback", "close"]
        assert _finished(exporter, "work").status.status_code == StatusCode.UNSET

    def test_asynccontextmanager_runs_the_except_block_of_the_body(self, exporter: InMemorySpanExporter) -> None:
        log: List[str] = []

        @contextlib.asynccontextmanager
        @task(name="work")
        async def transaction() -> AsyncIterator[str]:
            try:
                yield "connection"
            except ValueError:
                log.append("rollback")
                raise

        async def main() -> None:
            with pytest.raises(ValueError, match="query failed"):
                async with transaction():
                    raise ValueError("query failed")

        _run_in_thread(lambda: asyncio.run(main()))

        assert log == ["rollback"]
        assert _finished(exporter, "work").status.status_code == StatusCode.ERROR

    def test_send_throw_and_the_return_value_are_forwarded(self, exporter: InMemorySpanExporter) -> None:
        @task(name="work")
        def work() -> Any:
            received = yield "first"
            try:
                yield received
            except ValueError as error:
                yield f"caught {error}"
            return "result"

        def run() -> List[Any]:
            stream = work()
            seen = [next(stream), stream.send("sent"), stream.throw(ValueError("thrown"))]
            with pytest.raises(StopIteration) as stop:
                next(stream)
            return [*seen, stop.value.value]

        assert _run_in_thread(run) == ["first", "sent", "caught thrown", "result"]

    def test_asend_and_athrow_are_forwarded(self, exporter: InMemorySpanExporter) -> None:
        @task(name="work")
        async def work() -> Any:
            received = yield "first"
            try:
                yield received
            except ValueError as error:
                yield f"caught {error}"

        async def main() -> List[Any]:
            stream = work()
            return [await anext(stream), await stream.asend("sent"), await stream.athrow(ValueError("thrown"))]

        assert _run_in_thread(lambda: asyncio.run(main())) == ["first", "sent", "caught thrown"]

    def test_aclose_returns_after_the_body_has_cleaned_up(self, exporter: InMemorySpanExporter) -> None:
        log: List[str] = []

        @task(name="work")
        async def work() -> AsyncIterator[int]:
            try:
                yield 1
            finally:
                await asyncio.sleep(0)
                log.append("cleanup")

        async def main() -> None:
            stream = work()
            await anext(stream)
            await stream.aclose()
            log.append("closed")

        _run_in_thread(lambda: asyncio.run(main()))

        assert log == ["cleanup", "closed"]

    @pytest.mark.parametrize("kind", ["function", "stream"])
    def test_a_plain_iterator_without_generator_methods_still_works(
        self, exporter: InMemorySpanExporter, kind: str
    ) -> None:
        class Items:
            def __init__(self) -> None:
                self._items = iter(["1", "2"])

            def __iter__(self) -> "Items":
                return self

            def __next__(self) -> str:
                return next(self._items)

        @task(name="work")
        def work() -> Any:
            return _Body._response(Items())

        def run() -> None:
            stream = work().body_iterator
            assert next(stream) == "1"
            if kind == "function":
                stream.close()
            else:
                with pytest.raises(ValueError):
                    stream.throw(ValueError("stop"))

        _run_in_thread(run)

        expected = StatusCode.UNSET if kind == "function" else StatusCode.ERROR
        assert _finished(exporter, "work").status.status_code == expected


class TestNeverIterated:
    @pytest.mark.parametrize("kind", ["generator", "async-generator"])
    def test_a_generator_function_that_is_never_read_has_no_span(
        self, exporter: InMemorySpanExporter, kind: str
    ) -> None:
        before = len(RootSpanProcessor._root_spans)

        async def main() -> None:
            stream = await _Body.start(kind, None)
            assert len(RootSpanProcessor._root_spans) == before
            del stream
            _start_unrelated_span(exporter)
            _assert_no_leaked_state()

        _run_in_thread(lambda: asyncio.run(main()))

        assert [span.name for span in exporter.get_finished_spans()] == ["next"]

    @pytest.mark.parametrize("kind", ["function", "async-function", "sync-stream", "async-stream"])
    def test_a_function_whose_generator_is_never_read_ends_its_span(
        self, exporter: InMemorySpanExporter, kind: str
    ) -> None:
        before = len(RootSpanProcessor._root_spans)

        async def main() -> None:
            stream = await (_Body.start(kind, None) if "stream" in kind else _HeldOpen.start(kind))
            assert exporter.get_finished_spans() == ()
            del stream
            gc.collect()

        _run_in_thread(lambda: asyncio.run(main()))

        span = _finished(exporter, "work")
        assert span.attributes[CANCELLED_ATTR] is True
        assert span.status.status_code == StatusCode.UNSET
        assert len(RootSpanProcessor._root_spans) == before

    def test_wrong_arguments_are_recorded_and_raised_by_the_call(self, exporter: InMemorySpanExporter) -> None:
        @task(name="work")
        def work(required: int) -> Iterator[int]:
            yield required

        def run() -> None:
            with pytest.raises(TypeError):
                work()  # type: ignore[call-arg]
            _assert_no_leaked_state()

        _run_in_thread(run)

        assert _finished(exporter, "work").status.status_code == StatusCode.ERROR

    def test_discarding_a_generator_while_the_root_registry_is_locked_does_not_deadlock(
        self, exporter: InMemorySpanExporter
    ) -> None:
        """Garbage collection can run at any point, including inside the registry's own lock."""

        @task(name="work")
        def work() -> Any:
            return iter_items()

        def iter_items() -> Iterator[int]:
            yield 1

        def run() -> None:
            stream = work()
            with RootSpanProcessor._lock:
                del stream

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=5)

        assert not thread.is_alive()
        assert _finished(exporter, "work").attributes[CANCELLED_ATTR] is True


@pytest.mark.parametrize("is_generator", [False, True], ids=["function", "generator"])
def test_an_exception_that_cannot_be_converted_to_text_is_recorded_and_raised(
    exporter: InMemorySpanExporter, is_generator: bool
) -> None:
    class Unprintable(Exception):
        def __str__(self) -> str:
            raise RuntimeError("no text")

    original = Unprintable()

    @task(name="work")
    def function() -> None:
        raise original

    @task(name="work")
    def generator() -> Iterator[int]:
        raise original
        yield 1

    def run() -> None:
        with pytest.raises(Unprintable) as raised:
            list(generator()) if is_generator else function()
        assert raised.value is original

    _run_in_thread(run)

    span = _finished(exporter, "work")
    assert span.status.status_code == StatusCode.ERROR
    assert "Unprintable" in span.status.description
    assert [event.name for event in span.events] == ["exception"]
    assert span.events[0].attributes["exception.type"].endswith("Unprintable")


def test_a_finished_function_is_removed_from_the_span_registry(exporter: InMemorySpanExporter) -> None:
    @task(name="work")
    def work() -> None:
        assert SessionManager.get_span_by_name("work") is not None

    def run() -> None:
        work()
        _assert_no_registered_spans()

    _run_in_thread(run)
    _finished(exporter, "work")
