"""An Anthropic call that the ``anthropic`` library traces as well is counted once.

``anthropic`` 1.14.0 and newer makes its own span for each call, next to the one of the instrumentation, and
both have the usage. Netra's backend adds up the tokens of all spans, so only one of the two may keep them. It is
the one of the instrumentation, which has the messages, when that one is certain to end and to be exported.
"""

import asyncio
import contextvars
import importlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType
from typing import AbstractSet, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock

import pytest
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from wrapt import FunctionWrapper

from netra.config import Config, set_active_config
from netra.exporters.filtering_span_exporter import FilteringSpanExporter
from netra.instrumentation.anthropic_usage import InstrumentedCall, current_call, install, instrumented_call
from netra.instrumentation.instruments import InstrumentSet
from netra.instrumentation.reply_usage import RunUsage, calling_model, request_prepared, set_run_usage
from netra.instrumentation.traceloop_fixups import apply_traceloop_fixups
from netra.processors import instrumentation_span_processor
from netra.processors.instrumentation_span_processor import InstrumentationSpanProcessor
from netra.processors.local_filtering_span_processor import LocalFilteringSpanProcessor, block_spans_local
from netra.processors.root_instrument_filter_processor import RootInstrumentFilterProcessor
from netra.processors.span_io_processor import SpanIOProcessor
from netra.utils import resolve_cost_excluded_instruments, resolve_root_instruments

LIBRARY_SCOPE = "com.anthropic.sdk.python"
LIBRARY_SPAN = "anthropic.messages.create"
INSTRUMENTATION_SCOPE = "opentelemetry.instrumentation.anthropic"
INSTRUMENTATION_SPAN = "anthropic.chat"

LIBRARY_USAGE = {
    "gen_ai.usage.input_tokens": 137,
    "gen_ai.usage.output_tokens": 20,
    "gen_ai.usage.cache_read.input_tokens": 30,
    "gen_ai.usage.cache_write.input_tokens": 7,
}
INSTRUMENTATION_USAGE = {
    "gen_ai.usage.input_tokens": 137,
    "gen_ai.usage.output_tokens": 20,
    "gen_ai.usage.total_tokens": 157,
    "gen_ai.usage.cache_read.input_tokens": 30,
    "gen_ai.usage.cache_creation.input_tokens": 7,
}


class _Trace:
    """Netra's span processors and exporter, in the order of ``netra/tracer.py``."""

    def __init__(
        self,
        cost_excluded: AbstractSet[InstrumentSet] = frozenset(),
        blocked: Sequence[str] = (),
        root_instruments: Optional[AbstractSet[InstrumentSet]] = None,
        block_instruments: Optional[AbstractSet[InstrumentSet]] = None,
    ) -> None:
        set_active_config(Config(app_name="test", blocked_spans=list(blocked)))
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        root_names = resolve_root_instruments(root_instruments, block_instruments)
        self.provider.add_span_processor(RootInstrumentFilterProcessor(root_names or set()))
        self.provider.add_span_processor(LocalFilteringSpanProcessor())
        self.provider.add_span_processor(InstrumentationSpanProcessor(resolve_cost_excluded_instruments(cost_excluded)))
        self.provider.add_span_processor(SpanIOProcessor())
        self.provider.add_span_processor(SimpleSpanProcessor(FilteringSpanExporter(self.exporter, blocked)))

    def start(self, scope: str, name: str) -> Any:
        return self.provider.get_tracer(scope).start_span(name)

    def call(
        self,
        response_id: Optional[str] = "msg_1",
        library_usage: Dict[str, int] = LIBRARY_USAGE,
        library_scope: str = LIBRARY_SCOPE,
        scope: str = INSTRUMENTATION_SCOPE,
        usage: Dict[str, int] = INSTRUMENTATION_USAGE,
    ) -> None:
        """Make the two spans of a call: the one of the library starts later and ends first.

        Nothing says that the first one is certain to end, as for a stream that the instrumentation doesn't read.
        """
        span = self.start(scope, INSTRUMENTATION_SPAN)
        library_span = self.start(library_scope, LIBRARY_SPAN)
        _end(library_span, response_id if library_usage else None, library_usage)
        _end(span, response_id, usage)

    def usage(self) -> List[Tuple[str, int, int, int, int]]:
        """Name, prompt, completion, cache read and cache write tokens of the spans that the backend counts."""
        keys = ("prompt_tokens", "completion_tokens", "cache_read.input_tokens", "cache_creation.input_tokens")
        rows = []
        for span in self.exporter.get_finished_spans():
            counts = [int((span.attributes or {}).get(f"gen_ai.usage.{key}", 0)) for key in keys]
            if any(counts):
                rows.append((span.name, *counts))
        return rows  # type: ignore[return-value]

    def traced_call(
        self,
        response_id: Optional[str] = "msg_1",
        library_usage: Dict[str, int] = LIBRARY_USAGE,
        usage: Dict[str, int] = INSTRUMENTATION_USAGE,
    ) -> None:
        """Make the two spans of a call that the instrumentation follows to its end."""
        with instrumented_call():
            self.call(response_id, library_usage=library_usage, usage=usage)

    def attributes(self, name: str) -> Dict[str, Any]:
        """The attributes of the only span with the name."""
        (span,) = [span for span in self.exporter.get_finished_spans() if span.name == name]
        return dict(span.attributes or {})


def _end(span: Any, response_id: Optional[str], usage: Dict[str, int]) -> None:
    if response_id is not None:
        span.set_attribute("gen_ai.response.id", response_id)
    for key, value in usage.items():
        span.set_attribute(key, value)
    span.end()


@pytest.mark.parametrize("library_scope", [LIBRARY_SCOPE, f"{LIBRARY_SCOPE}.bedrock"])
@pytest.mark.parametrize(
    "scope", [INSTRUMENTATION_SCOPE, "opentelemetry.instrumentation.langchain"], ids=["anthropic", "langchain"]
)
def test_call_not_followed_to_its_end_is_counted_on_the_library_span(scope: str, library_scope: str) -> None:
    trace = _Trace()

    trace.call(scope=scope, library_scope=library_scope)

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]
    other = next(span for span in trace.exporter.get_finished_spans() if span.name == INSTRUMENTATION_SPAN)
    assert not [key for key in other.attributes if "usage" in key]
    assert other.attributes["gen_ai.response.id"] == "msg_1"


def test_followed_call_is_counted_on_the_span_with_the_messages() -> None:
    trace = _Trace()

    # A streamed reply, of which the instrumentation counts one output token too many
    trace.traced_call(
        usage={**INSTRUMENTATION_USAGE, "gen_ai.usage.output_tokens": 21, "gen_ai.usage.total_tokens": 158}
    )

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]
    assert trace.attributes(INSTRUMENTATION_SPAN)["gen_ai.usage.total_tokens"] == 157
    assert not [key for key in trace.attributes(LIBRARY_SPAN) if key.startswith("gen_ai.usage.")]


def test_followed_call_whose_usage_the_instrumentation_misses_is_counted_with_the_messages() -> None:
    trace = _Trace()

    trace.traced_call(usage=dict.fromkeys(INSTRUMENTATION_USAGE, 0))  # async with_raw_response

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


def test_followed_call_keeps_the_usage_that_only_the_instrumentation_has() -> None:
    trace = _Trace()

    trace.traced_call(library_usage={})  # with_streaming_response

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


@pytest.mark.parametrize("root_instruments", [{InstrumentSet.ANTHROPIC}, {InstrumentSet.FASTAPI}])
@pytest.mark.parametrize("response_id", ["same", None])
def test_repeated_or_missing_response_id_neither_loses_nor_doubles_tokens(
    root_instruments: AbstractSet[InstrumentSet], response_id: Optional[str]
) -> None:
    """A gateway can replay a reply with its id. The second call has no usage on the library's span."""
    trace = _Trace(root_instruments=root_instruments)
    _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), response_id, LIBRARY_USAGE)  # ``parse``

    with trace_api.use_span(trace.start("my_app", "app"), end_on_exit=True):
        trace.traced_call(response_id)
        trace.traced_call(response_id, library_usage={})

    counted_first = INSTRUMENTATION_SPAN if InstrumentSet.ANTHROPIC in root_instruments else LIBRARY_SPAN
    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN, counted_first, INSTRUMENTATION_SPAN]


def test_span_that_the_instrumentation_leaves_open_is_ended_with_the_tokens() -> None:
    trace = _Trace()

    with pytest.raises(asyncio.CancelledError):
        with instrumented_call():
            trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN)
            _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)
            raise asyncio.CancelledError

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]
    assert trace.attributes(INSTRUMENTATION_SPAN)["netra.entity.cancelled"] is True


@pytest.mark.parametrize(
    "error, status",
    [
        (KeyboardInterrupt(), StatusCode.ERROR),
        (StopIteration(), StatusCode.UNSET),
        (StopAsyncIteration(), StatusCode.UNSET),
    ],
    ids=lambda value: type(value).__name__,
)
def test_span_left_open_records_a_failure_but_not_the_end_of_a_stream(error: BaseException, status: StatusCode) -> None:
    trace = _Trace()

    with pytest.raises(type(error)):
        with instrumented_call():
            trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN)
            _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)
            raise error

    (span,) = [span for span in trace.exporter.get_finished_spans() if span.name == INSTRUMENTATION_SPAN]
    assert span.status.status_code is status
    assert "netra.entity.cancelled" not in span.attributes


def test_context_copied_during_a_call_does_not_keep_its_span() -> None:
    trace = _Trace()
    with instrumented_call():
        trace.call()
        context = contextvars.copy_context()  # As a task or a pooled connection does
        assert context.run(current_call) is not None

    assert context.run(current_call) is None
    calls = [value for value in context.values() if isinstance(value, InstrumentedCall)]
    assert [(call.span, call.usage) for call in calls] == [(None, None)]


def test_unfinished_call_closed_from_another_context_raises_nothing() -> None:
    async def call() -> None:
        with instrumented_call():
            await asyncio.sleep(1)

    async def start(coroutine: Any) -> None:
        coroutine.send(None)

    coroutine = call()
    asyncio.run(start(coroutine))

    coroutine.close()

    assert current_call() is None


def test_library_span_that_ends_during_another_call_keeps_its_tokens() -> None:
    trace = _Trace()
    with instrumented_call():
        abandoned = trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN)
        library_span = trace.start(LIBRARY_SCOPE, LIBRARY_SPAN)

    with instrumented_call():
        _end(library_span, "msg_0", LIBRARY_USAGE)  # Garbage collection closes the stream that was left early
        trace.call("msg_1")

    assert abandoned.is_recording()
    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN, INSTRUMENTATION_SPAN]


def test_call_without_an_instrumentation_span_during_another_call_keeps_its_tokens() -> None:
    trace = _Trace()

    with instrumented_call():
        span = trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN)
        library_span = trace.start(LIBRARY_SCOPE, LIBRARY_SPAN)
        _end(trace.start(LIBRARY_SCOPE, "inner"), "msg_2", LIBRARY_USAGE)  # An HTTP hook that calls ``parse``
        _end(library_span, "msg_1", LIBRARY_USAGE)
        _end(span, "msg_1", INSTRUMENTATION_USAGE)

    assert [name for name, *_ in trace.usage()] == ["inner", INSTRUMENTATION_SPAN]


def test_only_the_span_with_tokens_is_counted() -> None:
    trace = _Trace()
    trace.call(library_usage={})  # with_streaming_response

    # beta.messages.stream: the instrumentation's span ends before the reply and has zeros
    _end(trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN), None, dict.fromkeys(INSTRUMENTATION_USAGE, 0))
    _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_2", LIBRARY_USAGE)

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7), (LIBRARY_SPAN, 137, 20, 30, 7)]


def test_different_replies_are_all_counted_when_their_spans_overlap() -> None:
    trace = _Trace()
    first, second = (trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN) for _ in range(2))
    _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_2", LIBRARY_USAGE)
    _end(second, "msg_2", INSTRUMENTATION_USAGE)
    _end(first, "msg_1", INSTRUMENTATION_USAGE)  # The library has no span for it

    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN, INSTRUMENTATION_SPAN]


@pytest.mark.parametrize("is_followed", [False, True])
@pytest.mark.parametrize("is_reply_first", [False, True])
def test_reply_of_pydantic_ai_is_counted_once(is_reply_first: bool, is_followed: bool) -> None:
    trace = _Trace()
    run = RunUsage()
    token = context_api.attach(set_run_usage(run, context_api.get_current()))
    try:
        with calling_model():
            request_prepared()
            if is_reply_first:
                assert run.claim(trace.start("netra.instrumentation.pydantic_ai_slim", "reply"), has_tokens=True)
            trace.traced_call() if is_followed else trace.call()
    finally:
        context_api.detach(token)

    if is_reply_first:
        assert trace.usage() == []  # The span of the reply has the tokens
    else:
        assert not run.claim(trace.start("netra.instrumentation.pydantic_ai_slim", "reply"), has_tokens=True)
        assert trace.usage() == [(INSTRUMENTATION_SPAN if is_followed else LIBRARY_SPAN, 137, 20, 30, 7)]


def test_older_library_without_a_span_is_unchanged() -> None:
    trace = _Trace()
    _end(trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN), "msg_1", INSTRUMENTATION_USAGE)

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


def test_span_of_the_application_keeps_its_usage() -> None:
    trace = _Trace()

    trace.call(scope="my_app")

    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN, INSTRUMENTATION_SPAN]


@pytest.mark.parametrize("excluded", [InstrumentSet.ANTHROPIC, InstrumentSet.ALL])
@pytest.mark.parametrize("library_scope", [LIBRARY_SCOPE, f"{LIBRARY_SCOPE}.vertex"])
def test_excluded_call_is_not_counted(excluded: InstrumentSet, library_scope: str) -> None:
    trace = _Trace(cost_excluded={excluded})

    with instrumented_call():
        trace.call(library_scope=library_scope)
    trace.call("msg_2", library_scope=library_scope)

    assert len(trace.exporter.get_finished_spans()) == 4
    assert trace.usage() == []


def test_excluding_only_anthropic_leaves_the_tokens_to_langchain() -> None:
    trace = _Trace(cost_excluded={InstrumentSet.ANTHROPIC})

    trace.call(scope="opentelemetry.instrumentation.langchain")

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


@pytest.mark.parametrize("name", [LIBRARY_SPAN, INSTRUMENTATION_SPAN])
def test_blocked_span_leaves_the_tokens_to_the_other_one(name: str) -> None:
    exported = INSTRUMENTATION_SPAN if name == LIBRARY_SPAN else LIBRARY_SPAN

    trace = _Trace(blocked=[name])
    trace.traced_call()
    assert trace.usage() == [(exported, 137, 20, 30, 7)]

    trace = _Trace()
    with block_spans_local([name]):
        trace.traced_call()
    assert trace.usage() == [(exported, 137, 20, 30, 7)]


def test_tokens_survive_when_the_root_filter_drops_the_other_span() -> None:
    trace = _Trace(root_instruments={InstrumentSet.FASTAPI}, blocked=["hidden"])

    # The instrumentation's span is dropped at export, because its only parent is blocked
    with trace_api.use_span(trace.start("my_app", "hidden"), end_on_exit=True):
        trace.traced_call()

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]


def test_root_span_of_the_library_keeps_its_tokens_when_the_instrumentation_is_blocked() -> None:
    trace = _Trace(block_instruments={InstrumentSet.ANTHROPIC})

    _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]


def test_remembered_replies_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instrumentation_span_processor, "_MAX_COUNTED", 4)  # Two keys for each call
    trace = _Trace()
    waiting = [trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN) for _ in range(3)]
    for index in range(3):
        _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), f"msg_{index}", LIBRARY_USAGE)
    for index, span in enumerate(waiting):
        _end(span, f"msg_{index}", INSTRUMENTATION_USAGE)

    # The oldest was forgotten, so its other span keeps the tokens rather than losing them
    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN] * 3 + [INSTRUMENTATION_SPAN]


# The real instrumentation, whose private names Netra relies on, with a stand-in for the library

_INSTRUMENTATION_MODULE = "opentelemetry.instrumentation.anthropic"


class _FakeStream:
    """Ends the library's span when it was read to the end, like the library's own."""

    def __init__(self, trace: _Trace) -> None:
        self._library_span = trace.start(LIBRARY_SCOPE, LIBRARY_SPAN)
        self._is_read = False

    def __next__(self) -> Any:
        if self._is_read:
            _end(self._library_span, "msg_1", LIBRARY_USAGE)
            raise StopIteration
        self._is_read = True
        return MagicMock(type="ping")

    async def __anext__(self) -> Any:
        try:
            return next(self)
        except StopIteration:
            raise StopAsyncIteration from None


@pytest.fixture
def fake_library() -> Iterator[_Trace]:
    """Import the instrumentation again, on top of a library that has only what the tests call."""
    trace = _Trace()

    class Stream(_FakeStream):
        pass

    class AsyncStream(_FakeStream):
        pass

    class MessageStreamManager:
        def __enter__(self) -> Any:
            return Stream(trace)

    class AsyncMessageStreamManager:
        async def __aenter__(self) -> Any:
            return AsyncStream(trace)

    class Messages:
        _client = None

        def create(self, stream: bool = False) -> Any:
            if stream:
                return Stream(trace)
            _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)

        def stream(self) -> Any:
            return MessageStreamManager()

    class AsyncMessages:
        _client = None

        async def create(self, stream: bool = False) -> Any:
            if stream:
                return AsyncStream(trace)
            _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)

        def stream(self) -> Any:
            return AsyncMessageStreamManager()

    def is_replaced(name: str) -> bool:
        return name.partition(".")[0] == "anthropic" or f"{name}.".startswith(f"{_INSTRUMENTATION_MODULE}.")

    replaced = {name: module for name, module in sys.modules.items() if is_replaced(name)}
    for name in replaced:
        del sys.modules[name]
    contents: Dict[str, Dict[str, Any]] = {
        "anthropic": {},
        "anthropic._streaming": {"Stream": Stream, "AsyncStream": AsyncStream},
        "anthropic._tracing": {},
        "anthropic.resources": {},
        "anthropic.resources.messages": {"Messages": Messages, "AsyncMessages": AsyncMessages},
    }
    for name, content in contents.items():
        module = ModuleType(name)
        module.__path__ = []
        vars(module).update(content)
        sys.modules[name] = module
    try:
        instrumentor = importlib.import_module(_INSTRUMENTATION_MODULE).AnthropicInstrumentor()
        instrumentor.instrument(tracer_provider=trace.provider, skip_dep_check=True)
        yield trace
    finally:
        for name in [name for name in sys.modules if is_replaced(name)]:
            del sys.modules[name]
        sys.modules.update(replaced)
        if _INSTRUMENTATION_MODULE in replaced:
            setattr(sys.modules["opentelemetry.instrumentation"], "anthropic", replaced[_INSTRUMENTATION_MODULE])


async def _read_all(stream: Any) -> None:
    async for _ in stream:
        pass


async def _call_async(kind: str) -> None:
    messages = sys.modules["anthropic.resources.messages"].AsyncMessages()
    if kind == "create":
        await messages.create()
    elif kind == "create_stream":
        await _read_all(await messages.create(stream=True))
    else:
        await _read_all(await messages.stream().__aenter__())


def _call(kind: str) -> None:
    messages = sys.modules["anthropic.resources.messages"].Messages()
    if kind == "create":
        messages.create()
    elif kind == "create_stream":
        list(messages.create(stream=True))
    else:
        list(messages.stream().__enter__())


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["create", "create_stream", "stream"])
def test_private_names_of_the_instrumentation_are_still_there(fake_library: _Trace, kind: str, is_async: bool) -> None:
    apply_traceloop_fixups("ANTHROPIC")

    asyncio.run(_call_async(kind)) if is_async else _call(kind)

    assert fake_library.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


def test_missing_stream_class_leaves_only_its_calls_to_the_library_span(fake_library: _Trace) -> None:
    streaming = importlib.import_module(f"{_INSTRUMENTATION_MODULE}.streaming")
    del streaming.WrappedMessageStreamManager  # Another release has another name for it

    install()
    _call("create")

    assert [name for name, *_ in fake_library.usage()] == [INSTRUMENTATION_SPAN]
    assert isinstance(vars(streaming.AnthropicAsyncStream)["__anext__"], FunctionWrapper)


def test_library_without_its_own_spans_is_not_wrapped(fake_library: _Trace) -> None:
    streaming = importlib.import_module(f"{_INSTRUMENTATION_MODULE}.streaming")
    create = vars(sys.modules["anthropic.resources.messages"].Messages)["create"]
    del sys.modules["anthropic._tracing"]

    install()

    assert vars(sys.modules["anthropic.resources.messages"].Messages)["create"] is create
    assert not isinstance(vars(streaming.AnthropicStream)["__next__"], FunctionWrapper)


# The real library, when it is installed

_MESSAGE = {
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
}
_STALLING_MODEL = "claude-stalls"  # Its replies stop after the first events
_PARAMS: Dict[str, Any] = {
    "model": "claude-x",
    "max_tokens": 9,
    "messages": [{"role": "user", "content": "hi"}],
}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.served += 1  # type: ignore[attr-defined]
        usage = {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 7,
        }
        message = {**_MESSAGE, "id": f"msg_{self.server.served}", "usage": usage}  # type: ignore[attr-defined]
        if not request.get("stream"):
            return self._send("application/json", json.dumps(message))
        start = {**message, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 0}}
        events: List[Dict[str, Any]] = [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 20},
            },
            {"type": "message_stop"},
        ]
        body = [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events]
        if request["model"] != _STALLING_MODEL:
            return self._send("text/event-stream", "".join(body))
        self._send("text/event-stream", "".join(body[:3]), missing=1)
        self.wfile.flush()
        self.server.is_stalled.set()  # type: ignore[attr-defined]
        self.server.is_over.wait(10)  # type: ignore[attr-defined]

    def _send(self, content_type: str, body: str, missing: int = 0) -> None:
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body) + missing))
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def is_stalled() -> threading.Event:
    """Set when the server has sent the part of a reply after which it stops."""
    return threading.Event()


@pytest.fixture
def clients(is_stalled: threading.Event) -> Iterator[Tuple[Any, Any]]:
    """The sync and the async client of a library that makes its own spans, for a local server."""
    anthropic = pytest.importorskip("anthropic", minversion="1.14.0")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.served = 0  # type: ignore[attr-defined]
    server.is_stalled, server.is_over = is_stalled, threading.Event()  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = {"api_key": "fake", "base_url": f"http://127.0.0.1:{server.server_port}", "max_retries": 0}
    yield anthropic.Anthropic(**options), anthropic.AsyncAnthropic(**options)
    server.is_over.set()  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


def _read_stream(messages: Any) -> None:
    with messages.stream(**_PARAMS) as stream:
        stream.get_final_message()


async def _read_async_stream(client: Any) -> None:
    async with client.messages.stream(**_PARAMS) as stream:
        await stream.get_final_message()


async def _cancel_async_stream(client: Any, is_stalled: threading.Event) -> None:
    """Cancel the task while the instrumentation waits for the rest of the reply."""

    async def read() -> None:
        async with client.messages.stream(**{**_PARAMS, "model": _STALLING_MODEL}) as stream:
            await stream.get_final_message()

    task = asyncio.ensure_future(read())
    assert await asyncio.to_thread(is_stalled.wait, 10)
    while not task.done():  # Until the task has read what was sent, it may still be connecting
        await asyncio.sleep(0.05)
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _read_until(client: Any, last_event: str) -> None:
    with client.messages.stream(**_PARAMS) as stream:
        for event in stream:
            if event.type == last_event:
                break


def _read_in_two_ways(client: Any) -> None:
    with client.messages.stream(**_PARAMS) as stream:
        next(iter(stream))
        stream.get_final_text()  # Not through the instrumentation's wrapper
        list(stream)


async def _read_async_raw_response(client: Any) -> None:
    await client.messages.with_raw_response.create(**_PARAMS)


def _read_streaming_response(client: Any) -> None:
    with client.messages.with_streaming_response.create(**_PARAMS) as response:
        response.parse()


def _enter_streams_in_reverse(client: Any) -> None:
    left_early, read = client.messages.stream(**_PARAMS), client.messages.stream(**_PARAMS)
    with read as stream:
        stream.get_final_message()
    with left_early as stream:
        next(iter(stream))


def _parse_after_unused_stream(client: Any) -> None:
    client.messages.stream(**_PARAMS)
    client.messages.parse(**_PARAMS)


def _read_final_text(client: Any) -> None:
    with client.messages.stream(**_PARAMS) as stream:
        stream.get_final_text()


# Each way to call the library, and the span that is counted for each reply
CALLS: Dict[str, Tuple[Callable[[Any, Any], Any], List[str]]] = {
    "create": (lambda client, _: client.messages.create(**_PARAMS), [INSTRUMENTATION_SPAN]),
    "create_stream": (lambda client, _: list(client.messages.create(**_PARAMS, stream=True)), [INSTRUMENTATION_SPAN]),
    "raw_response": (lambda client, _: client.messages.with_raw_response.create(**_PARAMS), [INSTRUMENTATION_SPAN]),
    "async_raw_response": (lambda _, client: asyncio.run(_read_async_raw_response(client)), [INSTRUMENTATION_SPAN]),
    "streaming_response": (lambda client, _: _read_streaming_response(client), [INSTRUMENTATION_SPAN]),
    "stream": (lambda client, _: _read_stream(client.messages), [INSTRUMENTATION_SPAN]),
    "beta_create": (lambda client, _: client.beta.messages.create(**_PARAMS), [INSTRUMENTATION_SPAN]),
    "async_create": (lambda _, client: asyncio.run(client.messages.create(**_PARAMS)), [INSTRUMENTATION_SPAN]),
    "async_stream": (lambda _, client: asyncio.run(_read_async_stream(client)), [INSTRUMENTATION_SPAN]),
    "stream_left_early": (lambda client, _: _read_until(client, "message_start"), [LIBRARY_SPAN]),
    "stream_left_at_its_last_event": (lambda client, _: _read_until(client, "message_stop"), [LIBRARY_SPAN]),
    "stream_final_text": (lambda client, _: _read_final_text(client), [LIBRARY_SPAN]),
    "stream_read_in_two_ways": (lambda client, _: _read_in_two_ways(client), [LIBRARY_SPAN]),
    "parse": (lambda client, _: client.messages.parse(**_PARAMS), [LIBRARY_SPAN]),
    "beta_stream": (lambda client, _: _read_stream(client.beta.messages), [LIBRARY_SPAN]),
    "streams_in_reverse": (lambda client, _: _enter_streams_in_reverse(client), [INSTRUMENTATION_SPAN, LIBRARY_SPAN]),
    "parse_after_unused_stream": (lambda client, _: _parse_after_unused_stream(client), [LIBRARY_SPAN]),
}


@pytest.fixture
def real_trace(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Trace]:
    """Instrument the library like Netra does, and undo it completely."""
    from anthropic.resources.beta.messages import messages as beta
    from anthropic.resources.messages import messages
    from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor, streaming

    instrumentor = AnthropicInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    for owner in (messages.Messages, messages.AsyncMessages, beta.Messages, beta.AsyncMessages):
        monkeypatch.setattr(owner, "create", vars(owner)["create"])
    for owner, name in (
        (streaming.AnthropicStream, "__next__"),
        (streaming.AnthropicAsyncStream, "__anext__"),
        (streaming.WrappedMessageStreamManager, "__enter__"),
        (streaming.WrappedAsyncMessageStreamManager, "__aenter__"),
    ):
        monkeypatch.setattr(owner, name, vars(owner)[name])

    trace = _Trace()
    monkeypatch.setattr(trace_api, "_TRACER_PROVIDER", trace.provider)
    instrumentor.instrument(tracer_provider=trace.provider, skip_dep_check=True)
    apply_traceloop_fixups("ANTHROPIC")
    yield trace
    instrumentor.uninstrument()


def _new_client(client: Any) -> Any:
    """A client that takes its tracer from the current provider."""
    return type(client)(api_key="fake", base_url=client.base_url, max_retries=0)


@pytest.mark.usefixtures("loopback_only")
@pytest.mark.parametrize("name", CALLS)
def test_reply_of_the_real_library_is_counted_once(clients: Tuple[Any, Any], real_trace: _Trace, name: str) -> None:
    call, counted_spans = CALLS[name]

    call(*(_new_client(client) for client in clients))

    rows = real_trace.usage()
    assert [row[0] for row in rows] == counted_spans
    assert all((prompt, read, write) == (137, 30, 7) for _, prompt, _, read, write in rows)
    if "early" not in name and "reverse" not in name:
        assert [row[2] for row in rows] == [20]


@pytest.mark.usefixtures("loopback_only")
def test_call_without_a_surrounding_span_has_its_tokens_in_the_trace_with_the_messages(
    clients: Tuple[Any, Any], real_trace: _Trace
) -> None:
    _new_client(clients[0]).messages.create(**_PARAMS)

    spans = {span.name: span for span in real_trace.exporter.get_finished_spans()}
    assert spans[INSTRUMENTATION_SPAN].context.trace_id != spans[LIBRARY_SPAN].context.trace_id
    attributes = spans[INSTRUMENTATION_SPAN].attributes
    assert "hi" in str(attributes.get("gen_ai.input.messages") or attributes.get("input"))
    assert [row[0] for row in real_trace.usage()] == [INSTRUMENTATION_SPAN]


@pytest.mark.usefixtures("loopback_only")
def test_cancelled_stream_of_the_real_library_is_counted_once(
    clients: Tuple[Any, Any], real_trace: _Trace, is_stalled: threading.Event
) -> None:
    asyncio.run(_cancel_async_stream(_new_client(clients[1]), is_stalled))

    assert real_trace.usage() == [(INSTRUMENTATION_SPAN, 137, 0, 30, 7)]
    assert real_trace.attributes(INSTRUMENTATION_SPAN)["netra.entity.cancelled"] is True
