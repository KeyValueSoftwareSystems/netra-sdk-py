"""An Anthropic call that the ``anthropic`` library traces as well is counted once.

``anthropic`` 1.14.0 and newer makes its own span for each call, next to the one of the instrumentation, and
both have the usage. Netra's backend adds up the tokens of all spans, so only one of the two may keep them.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import AbstractSet, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest
from opentelemetry import context as context_api
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra.config import Config, set_active_config
from netra.exporters.filtering_span_exporter import FilteringSpanExporter
from netra.instrumentation.instruments import InstrumentSet
from netra.instrumentation.reply_usage import RunUsage, calling_model, request_prepared, set_run_usage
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
        response_id: str = "msg_1",
        library_usage: Dict[str, int] = LIBRARY_USAGE,
        library_scope: str = LIBRARY_SCOPE,
        scope: str = INSTRUMENTATION_SCOPE,
    ) -> None:
        """Make the two spans of a call: the one of the library starts later and ends first."""
        span = self.start(scope, INSTRUMENTATION_SPAN)
        library_span = self.start(library_scope, LIBRARY_SPAN)
        _end(library_span, response_id if library_usage else None, library_usage)
        _end(span, response_id, INSTRUMENTATION_USAGE)

    def usage(self) -> List[Tuple[str, int, int, int, int]]:
        """Name, prompt, completion, cache read and cache write tokens of the spans that the backend counts."""
        keys = ("prompt_tokens", "completion_tokens", "cache_read.input_tokens", "cache_creation.input_tokens")
        rows = []
        for span in self.exporter.get_finished_spans():
            counts = [int((span.attributes or {}).get(f"gen_ai.usage.{key}", 0)) for key in keys]
            if any(counts):
                rows.append((span.name, *counts))
        return rows  # type: ignore[return-value]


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
def test_call_with_two_spans_is_counted_once(scope: str, library_scope: str) -> None:
    trace = _Trace()

    trace.call(scope=scope, library_scope=library_scope)

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]
    other = next(span for span in trace.exporter.get_finished_spans() if span.name == INSTRUMENTATION_SPAN)
    assert not [key for key in other.attributes if "usage" in key]
    assert other.attributes["gen_ai.response.id"] == "msg_1"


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


@pytest.mark.parametrize("is_reply_first", [False, True])
def test_reply_of_pydantic_ai_is_counted_once(is_reply_first: bool) -> None:
    trace = _Trace()
    run = RunUsage()
    token = context_api.attach(set_run_usage(run, context_api.get_current()))
    try:
        with calling_model():
            request_prepared()
            if is_reply_first:
                assert run.claim(trace.start("netra.instrumentation.pydantic_ai_slim", "reply"), has_tokens=True)
            trace.call()
    finally:
        context_api.detach(token)

    if is_reply_first:
        assert trace.usage() == []  # The span of the reply has the tokens
    else:
        assert not run.claim(trace.start("netra.instrumentation.pydantic_ai_slim", "reply"), has_tokens=True)
        assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]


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

    trace.call(library_scope=library_scope)

    assert len(trace.exporter.get_finished_spans()) == 2
    assert trace.usage() == []


def test_excluding_only_anthropic_leaves_the_tokens_to_langchain() -> None:
    trace = _Trace(cost_excluded={InstrumentSet.ANTHROPIC})

    trace.call(scope="opentelemetry.instrumentation.langchain")

    assert trace.usage() == [(INSTRUMENTATION_SPAN, 137, 20, 30, 7)]


@pytest.mark.parametrize("name", [LIBRARY_SPAN, INSTRUMENTATION_SPAN])
def test_blocked_span_leaves_the_tokens_to_the_other_one(name: str) -> None:
    exported = INSTRUMENTATION_SPAN if name == LIBRARY_SPAN else LIBRARY_SPAN

    trace = _Trace(blocked=[name])
    trace.call()
    assert trace.usage() == [(exported, 137, 20, 30, 7)]

    trace = _Trace()
    with block_spans_local([name]):
        trace.call()
    assert trace.usage() == [(exported, 137, 20, 30, 7)]


def test_tokens_survive_when_the_root_filter_drops_the_other_span() -> None:
    trace = _Trace(root_instruments={InstrumentSet.FASTAPI}, blocked=["hidden"])

    # The instrumentation's span is dropped at export, because its only parent is blocked
    with trace_api.use_span(trace.start("my_app", "hidden"), end_on_exit=True):
        trace.call()

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]


def test_root_span_of_the_library_keeps_its_tokens_when_the_instrumentation_is_blocked() -> None:
    trace = _Trace(block_instruments={InstrumentSet.ANTHROPIC})

    _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), "msg_1", LIBRARY_USAGE)

    assert trace.usage() == [(LIBRARY_SPAN, 137, 20, 30, 7)]


def test_remembered_replies_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instrumentation_span_processor, "_MAX_COUNTED_RESPONSES", 2)
    trace = _Trace()
    waiting = [trace.start(INSTRUMENTATION_SCOPE, INSTRUMENTATION_SPAN) for _ in range(3)]
    for index in range(3):
        _end(trace.start(LIBRARY_SCOPE, LIBRARY_SPAN), f"msg_{index}", LIBRARY_USAGE)
    for index, span in enumerate(waiting):
        _end(span, f"msg_{index}", INSTRUMENTATION_USAGE)

    # The oldest was forgotten, so its other span keeps the tokens rather than losing them
    assert [name for name, *_ in trace.usage()] == [LIBRARY_SPAN] * 3 + [INSTRUMENTATION_SPAN]


# The real library, when it is installed

_MESSAGE = {
    "type": "message",
    "role": "assistant",
    "model": "claude-x",
    "content": [{"type": "text", "text": "Hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
}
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
        self._send("text/event-stream", "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events))

    def _send(self, content_type: str, body: str) -> None:
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def clients() -> Iterator[Tuple[Any, Any]]:
    """The sync and the async client of a library that makes its own spans, for a local server."""
    anthropic = pytest.importorskip("anthropic", minversion="1.14.0")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.served = 0  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    options = {"api_key": "fake", "base_url": f"http://127.0.0.1:{server.server_port}", "max_retries": 0}
    yield anthropic.Anthropic(**options), anthropic.AsyncAnthropic(**options)
    server.shutdown()
    server.server_close()


def _read_stream(messages: Any) -> None:
    with messages.stream(**_PARAMS) as stream:
        stream.get_final_message()


async def _read_async_stream(client: Any) -> None:
    async with client.messages.stream(**_PARAMS) as stream:
        await stream.get_final_message()


def _leave_stream_early(client: Any) -> None:
    with client.messages.stream(**_PARAMS) as stream:
        next(iter(stream))


CALLS: Dict[str, Callable[[Any, Any], Any]] = {
    "create": lambda client, _: client.messages.create(**_PARAMS),
    "create_stream": lambda client, _: list(client.messages.create(**_PARAMS, stream=True)),
    "stream": lambda client, _: _read_stream(client.messages),
    "stream_left_early": lambda client, _: _leave_stream_early(client),
    "parse": lambda client, _: client.messages.parse(**_PARAMS),
    "beta_create": lambda client, _: client.beta.messages.create(**_PARAMS),
    "beta_stream": lambda client, _: _read_stream(client.beta.messages),
    "async_create": lambda _, client: asyncio.run(client.messages.create(**_PARAMS)),
    "async_stream": lambda _, client: asyncio.run(_read_async_stream(client)),
}


@pytest.mark.usefixtures("loopback_only")
@pytest.mark.parametrize("call", CALLS)
def test_call_of_the_real_library_is_counted_once(
    clients: Tuple[Any, Any], monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    from opentelemetry.instrumentation.anthropic import AnthropicInstrumentor

    trace = _Trace()
    monkeypatch.setattr(trace_api, "_TRACER_PROVIDER", trace.provider)
    client, async_client = (type(c)(api_key="fake", base_url=c.base_url, max_retries=0) for c in clients)
    instrumentor = AnthropicInstrumentor()
    if instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.uninstrument()
    instrumentor.instrument(tracer_provider=trace.provider, skip_dep_check=True)
    try:
        CALLS[call](client, async_client)
    finally:
        instrumentor.uninstrument()

    completion_tokens = 0 if call == "stream_left_early" else 20
    assert [row[1:] for row in trace.usage()] == [(137, completion_tokens, 30, 7)]
