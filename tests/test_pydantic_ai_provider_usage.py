"""The tokens of a Pydantic AI reply when the client of the provider may be traced as well.

Netra's backend adds up the tokens of all spans in a trace. So whatever is traced, the tokens of each reply
have to be on one span. The tests run the real provider clients against a local server, whose replies all
have different token counts.
"""

import asyncio
import gc
import inspect
import itertools
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from typing import AbstractSet, Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from wrapt import FunctionWrapper

from netra.config import Config, set_active_config
from netra.exporters.filtering_span_exporter import FilteringSpanExporter
from netra.instrumentation.instruments import InstrumentSet
from netra.instrumentation.libraries.pydantic_ai import NetraPydanticAIInstrumentor
from netra.processors.instrumentation_span_processor import InstrumentationSpanProcessor
from netra.processors.local_filtering_span_processor import LocalFilteringSpanProcessor
from netra.processors.span_io_processor import SpanIOProcessor
from netra.span_wrapper import SpanWrapper
from netra.utils import resolve_cost_excluded_instruments

pydantic_ai = pytest.importorskip("pydantic_ai", exc_type=ImportError)

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart  # noqa: E402
from pydantic_ai.models.fallback import FallbackModel  # noqa: E402
from pydantic_ai.models.function import FunctionModel  # noqa: E402
from pydantic_ai.usage import RequestUsage  # noqa: E402

pytestmark = pytest.mark.usefixtures("loopback_only")

COMPLETION_TOKENS = 7
CACHED_TOKENS = 40


class _Server(ThreadingHTTPServer):
    """Answers like the providers. ``tools`` are the tools that the next replies call."""

    daemon_threads = True
    request_queue_size = 64

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.tools: List[str] = []
        self.statuses: List[int] = []
        self.served: List[int] = []  # The prompt tokens of each reply
        self.pause: Optional[threading.Event] = None  # Streams wait for it after their first piece
        self.has_usage = True
        self._counts = itertools.count(100)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def next_usage(self) -> Dict[str, int]:
        self.served.append(next(self._counts))
        prompt_tokens = self.served[-1]
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": COMPLETION_TOKENS,
            "total_tokens": prompt_tokens + COMPLETION_TOKENS,
        }


def _aws_event(name: str, body: Dict[str, Any]) -> bytes:
    """Encode an event of the binary stream that AWS uses."""
    payload = json.dumps(body).encode()
    values = {":event-type": name, ":content-type": "application/json", ":message-type": "event"}
    headers = b"".join(
        bytes([len(key)]) + key.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()
        for key, value in values.items()
    )
    prelude = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + payload
    return message + struct.pack(">I", zlib.crc32(message))


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def do_POST(self) -> None:
        size = int(self.headers.get("content-length") or 0)
        request = json.loads(self.rfile.read(size) or b"{}")
        if self.server.statuses and (status := self.server.statuses.pop(0)) != 200:
            return self._send(status, "application/json", [b'{"error": {"message": "busy"}}'])
        tool = self.server.tools.pop(0) if self.server.tools else None
        usage = self.server.next_usage()
        if "generateContent" in self.path or "streamGenerateContent" in self.path:
            self._answer_gemini(tool, usage, "streamGenerateContent" in self.path)
        elif "/converse" in self.path:
            self._answer_bedrock(tool, usage, self.path.endswith("stream"))
        elif self.path.endswith("/v2/chat"):
            self._answer_cohere(tool, usage)
        else:
            self._answer_chat(tool, usage, bool(request.get("stream")))

    def _answer_chat(self, tool: Optional[str], usage: Dict[str, Any], is_stream: bool) -> None:
        call = {"index": 0, "id": "call-1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
        message: Dict[str, Any] = {"role": "assistant", "content": None if tool else "Hello"}
        if tool:
            message["tool_calls"] = [call]
        usage["prompt_tokens_details"] = {"cached_tokens": CACHED_TOKENS}
        reply = {"id": "c-1", "created": 1, "model": "m-1", "object": "chat.completion"}
        reason = "tool_calls" if tool else "stop"
        if not is_stream:
            body = {**reply, "choices": [{"index": 0, "message": message, "finish_reason": reason}], "usage": usage}
            return self._send(200, "application/json", [json.dumps(body).encode()])
        reply["object"] = "chat.completion.chunk"
        chunks: List[Any] = [
            {**reply, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
            {**reply, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
        ]
        if self.server.has_usage:
            chunks[-1].update({"usage": usage, "x_groq": {"id": "r-1", "usage": usage}})
        self._send_events(chunks, "data: [DONE]\n\n")

    def _answer_gemini(self, tool: Optional[str], usage: Dict[str, Any], is_stream: bool) -> None:
        part = {"functionCall": {"name": tool, "args": {}}} if tool else {"text": "Hello"}
        body = {
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
            "modelVersion": "m-1",
            "responseId": "r-1",
            "usageMetadata": {
                "promptTokenCount": usage["prompt_tokens"],
                "candidatesTokenCount": usage["completion_tokens"],
                "totalTokenCount": usage["total_tokens"],
            },
        }
        if is_stream:
            return self._send_events([body], "")
        self._send(200, "application/json", [json.dumps(body).encode()])

    def _answer_cohere(self, tool: Optional[str], usage: Dict[str, Any]) -> None:
        message: Dict[str, Any] = {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}
        if tool:
            call = {"id": "call-1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
            message = {"role": "assistant", "tool_calls": [call]}
        tokens = {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"]}
        body = {"id": "c-1", "finish_reason": "COMPLETE", "message": message}
        body["usage"] = {"billed_units": tokens, "tokens": tokens}
        self._send(200, "application/json", [json.dumps(body).encode()])

    def _answer_bedrock(self, tool: Optional[str], usage: Dict[str, Any], is_stream: bool) -> None:
        tokens = {
            "inputTokens": usage["prompt_tokens"],
            "outputTokens": usage["completion_tokens"],
            "totalTokens": usage["total_tokens"],
        }
        reason = "tool_use" if tool else "end_turn"
        if not is_stream:
            part = {"toolUse": {"toolUseId": "call-1", "name": tool, "input": {}}} if tool else {"text": "Hello"}
            message = {"message": {"role": "assistant", "content": [part]}}
            body = {"output": message, "stopReason": reason, "usage": tokens, "metrics": {"latencyMs": 1}}
            return self._send(200, "application/json", [json.dumps(body).encode()])
        call = {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "call-1", "name": tool}}}
        start = [_aws_event("contentBlockStart", call)] if tool else []
        delta = {"toolUse": {"input": "{}"}} if tool else {"text": "Hello"}
        events = [
            _aws_event("messageStart", {"role": "assistant"}),
            *start,
            _aws_event("contentBlockDelta", {"contentBlockIndex": 0, "delta": delta}),
            _aws_event("contentBlockStop", {"contentBlockIndex": 0}),
            _aws_event("messageStop", {"stopReason": reason}),
            _aws_event("metadata", {"usage": tokens, "metrics": {"latencyMs": 1}}),
        ]
        self._send(200, "application/vnd.amazon.eventstream", events)

    def _send_events(self, events: List[Any], end: str) -> None:
        pieces = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
        self._send(200, "text/event-stream", [*pieces, end.encode()])

    def _send(self, status: int, content_type: str, pieces: List[bytes]) -> None:
        self.send_response(status)
        self.send_header("content-type", content_type)
        if content_type == "application/json":
            self.send_header("content-length", str(sum(map(len, pieces))))
        self.end_headers()
        try:
            for number, piece in enumerate(pieces):
                if number == 1 and self.server.pause is not None:
                    self.server.pause.wait(5)
                self.wfile.write(piece)
                self.wfile.flush()
        except OSError:
            pass  # The client stopped reading

    def log_message(self, *args: Any) -> None:
        pass


# Real models of Pydantic AI, with the client of the provider


def _openai(url: str) -> Any:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    client = import_module("openai").AsyncOpenAI(api_key="fake", base_url=f"{url}/v1", max_retries=0)
    return OpenAIChatModel("m-1", provider=OpenAIProvider(openai_client=client))


def _groq(url: str) -> Any:
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

    client = import_module("groq").AsyncGroq(api_key="fake", base_url=url, max_retries=0)
    return GroqModel("m-1", provider=GroqProvider(groq_client=client))


def _google(url: str) -> Any:
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    client = import_module("google.genai").Client(api_key="fake", http_options={"base_url": url})
    return GoogleModel("m-1", provider=GoogleProvider(client=client))


def _mistral(url: str) -> Any:
    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

    try:
        client_class = import_module("mistralai.client").Mistral
    except (ImportError, AttributeError):
        client_class = import_module("mistralai").Mistral
    return MistralModel("m-1", provider=MistralProvider(mistral_client=client_class(api_key="fake", server_url=url)))


def _cohere(url: str) -> Any:
    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

    client = import_module("cohere").AsyncClientV2(api_key="fake", base_url=url)
    return CohereModel("m-1", provider=CohereProvider(cohere_client=client))


def _bedrock(url: str) -> Any:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    keys = {"aws_access_key_id": "fake", "aws_secret_access_key": "fake", "region_name": "us-east-1"}
    client = import_module("boto3").client("bedrock-runtime", endpoint_url=url, **keys)
    return BedrockConverseModel("m-1", provider=BedrockProvider(bedrock_client=client))


# The model, and the module and class of the instrumentation of its client
PROVIDERS: Dict[str, Tuple[Callable[[str], Any], str, str]] = {
    "openai": (_openai, "netra.instrumentation.libraries.openai", "NetraOpenAIInstrumentor"),
    "groq": (_groq, "netra.instrumentation.libraries.groq", "NetraGroqInstrumentor"),
    "google": (_google, "netra.instrumentation.libraries.google_genai", "NetraGoogleGenAiInstrumentor"),
    "mistral": (_mistral, "netra.instrumentation.libraries.mistralai", "MistralAiInstrumentor"),
    "cohere": (_cohere, "netra.instrumentation.libraries.cohere", "CohereInstrumentor"),
    "bedrock": (_bedrock, "opentelemetry.instrumentation.bedrock", "BedrockInstrumentor"),
}

# The instrumentations of these don't remove their wrappers, so each test starts without them and puts them back
LEFT_WRAPPED = (
    "openai.resources.chat.completions",
    "openai.resources.embeddings",
    "openai.resources.responses",
    "groq.resources.chat.completions",
    "google.genai.models",
)


def _remove_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LEFT_WRAPPED:
        try:
            module = import_module(name)
        except ImportError:
            continue
        for owner in filter(inspect.isclass, vars(module).values()):
            for method, function in list(vars(owner).items()):
                if inspect.isfunction(function) or isinstance(function, FunctionWrapper):
                    while isinstance(function, FunctionWrapper):
                        function = function.__wrapped__
                    monkeypatch.setattr(owner, method, function)


@pytest.fixture
def server() -> Iterator[_Server]:
    server = _Server()
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


class _Trace:
    """Instruments Pydantic AI and the clients of providers, and reads the tokens from what is exported."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self._instrumentors: List[Any] = []

    def start(
        self, *providers: str, cost_excluded: AbstractSet[InstrumentSet] = frozenset(), blocked: Tuple[str, ...] = ()
    ) -> None:
        set_active_config(Config(app_name="test", blocked_spans=list(blocked)))
        provider = TracerProvider()
        provider.add_span_processor(LocalFilteringSpanProcessor())
        provider.add_span_processor(InstrumentationSpanProcessor(resolve_cost_excluded_instruments(cost_excluded)))
        provider.add_span_processor(SpanIOProcessor())
        provider.add_span_processor(SimpleSpanProcessor(FilteringSpanExporter(self.exporter, blocked)))
        self.tracer = provider.get_tracer("netra.instrumentation.openai")
        instrumentors: List[Any] = [NetraPydanticAIInstrumentor()]
        try:
            for name in providers:
                _, module, class_name = PROVIDERS[name]
                instrumentors.append(getattr(import_module(module), class_name)())
            for instrumentor in instrumentors:
                if instrumentor.is_instrumented_by_opentelemetry:
                    instrumentor.uninstrument()  # Another test file left it on, with its own exporter
                instrumentor.instrument(tracer_provider=provider, skip_dep_check=True)
                self._instrumentors.append(instrumentor)
        except ImportError as e:
            pytest.skip(str(e))

    def stop(self) -> None:
        for instrumentor in self._instrumentors:
            instrumentor.uninstrument()

    def tokens(self, name: str = "prompt_tokens") -> List[Tuple[bool, int]]:
        """The non-zero counts on the spans, and whether the span is one of Pydantic AI."""
        counts = []
        for span in self.exporter.get_finished_spans():
            count = int(span.attributes.get(f"gen_ai.usage.{name}", 0))
            if count:
                counts.append((span.name.startswith("pydantic_ai."), count))
        return sorted(counts, key=lambda item: item[1])


@pytest.fixture
def trace(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Trace]:
    _remove_wrappers(monkeypatch)
    trace = _Trace()
    yield trace
    trace.stop()


def _model(name: str, server: _Server) -> Any:
    try:
        return PROVIDERS[name][0](server.url)
    except ImportError as e:
        pytest.skip(str(e))


def _untraced_model(*replies: Any) -> Any:
    """A model that calls the tool that is named after a count of prompt tokens, or answers "Hello"."""
    remaining = list(replies)

    def reply(*args: Any) -> ModelResponse:
        prompt_tokens = remaining.pop(0)
        tool = remaining.pop(0) if remaining else None
        part = ToolCallPart(tool, {}) if tool else TextPart("Hello")
        return ModelResponse(parts=[part], usage=RequestUsage(input_tokens=prompt_tokens, output_tokens=1))

    return FunctionModel(reply)


def _agent(model: Any) -> Any:
    agent: Any = pydantic_ai.Agent(model)

    @agent.tool_plain
    def look_up() -> str:
        return "found"

    return agent


async def _read_stream(agent: Any) -> Any:
    async with agent.run_stream("hi") as result:
        return await result.get_output()


async def _read_iter(agent: Any) -> Any:
    async with agent.iter("hi") as run:
        async for _ in run:
            pass
        return run.result.output


async def _read_node_streams(agent: Any) -> Any:
    async with agent.iter("hi") as run:
        async for node in run:
            if pydantic_ai.Agent.is_model_request_node(node):
                async with node.stream(run.ctx) as stream:
                    async for _ in stream:
                        pass
        return run.result.output


async def _run(agent: Any) -> Any:
    return (await agent.run("hi")).output


async def _read_events(agent: Any) -> Any:
    if not hasattr(agent, "run_stream_events"):
        pytest.skip("This release has no run_stream_events")
    async with agent.run_stream_events("hi") as events:
        return [event async for event in events][-1].result.output


def _read_stream_sync(agent: Any) -> Any:
    if not hasattr(agent, "run_stream_sync"):
        pytest.skip("This release has no run_stream_sync")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return agent.run_stream_sync("hi").get_output()
    finally:
        gc.collect()
        loop.run_until_complete(loop.shutdown_asyncgens())
        asyncio.set_event_loop(None)
        loop.close()


ENTRY_POINTS: Dict[str, Callable[[Any], Any]] = {
    "run": lambda agent: asyncio.run(_run(agent)),
    "run_sync": lambda agent: agent.run_sync("hi").output,
    "iter": lambda agent: asyncio.run(_read_iter(agent)),
    "run_stream": lambda agent: asyncio.run(_read_stream(agent)),
    "node_stream": lambda agent: asyncio.run(_read_node_streams(agent)),
    "run_stream_events": lambda agent: asyncio.run(_read_events(agent)),
    "run_stream_sync": _read_stream_sync,
}


@pytest.mark.parametrize("is_traced", [True, False], ids=["traced", "untraced"])
@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_each_reply_is_counted_once(
    server: _Server, trace: _Trace, provider: str, entry_point: str, is_traced: bool
) -> None:
    if provider == "cohere" and "stream" in entry_point:
        pytest.skip("Pydantic AI does not stream replies of Cohere")
    server.tools = ["look_up"]
    trace.start(*[provider] if is_traced else [])
    model = _model(provider, server)

    assert ENTRY_POINTS[entry_point](_agent(model)) == "Hello"

    assert len(server.served) == 2
    assert trace.tokens() == [(not is_traced, count) for count in server.served]
    assert trace.tokens("completion_tokens") == [(not is_traced, COMPLETION_TOKENS)] * 2


@pytest.mark.parametrize("is_traced", [True, False], ids=["traced", "untraced"])
def test_cached_tokens_are_on_the_same_span(server: _Server, trace: _Trace, is_traced: bool) -> None:
    trace.start(*["openai"] if is_traced else [])

    _agent(_model("openai", server)).run_sync("hi")

    assert trace.tokens("cache_read_input_tokens") == [(not is_traced, CACHED_TOKENS)]
    assert trace.tokens() == [(not is_traced, server.served[0])]


def test_provider_that_a_tool_calls_does_not_hide_the_reply(server: _Server, trace: _Trace) -> None:
    trace.start("openai")
    client = _model("openai", server).client
    agent = pydantic_ai.Agent(_untraced_model(1000, "ask", 2000))

    @agent.tool_plain
    async def ask() -> str:
        reply = await client.chat.completions.create(model="m-1", messages=[{"role": "user", "content": "hi"}])
        return reply.choices[0].message.content

    assert agent.run_sync("hi").output == "Hello"
    assert trace.tokens() == [(False, server.served[0]), (True, 1000), (True, 2000)]


def test_provider_that_instructions_call_does_not_hide_the_reply(server: _Server, trace: _Trace) -> None:
    trace.start("openai")
    client = _model("openai", server).client
    agent = pydantic_ai.Agent(_untraced_model(1000))

    @agent.system_prompt
    async def write_prompt() -> str:
        reply = await client.chat.completions.create(model="m-1", messages=[{"role": "user", "content": "hi"}])
        return reply.choices[0].message.content

    asyncio.run(_run(agent))
    assert trace.tokens() == [(False, server.served[0]), (True, 1000)]


def test_application_that_calls_a_provider_while_it_reads_the_reply(server: _Server, trace: _Trace) -> None:
    trace.start("openai")
    client = _model("openai", server).client

    async def stream(messages: Any, info: Any) -> Any:
        yield "Hello"

    async def run() -> int:
        async with pydantic_ai.Agent(FunctionModel(stream_function=stream)).run_stream("hi") as result:
            async for _ in result.stream_output(debounce_by=None):
                await client.chat.completions.create(model="m-1", messages=[{"role": "user", "content": "hi"}])
            return result.usage.input_tokens if not callable(result.usage) else result.usage().input_tokens

    prompt_tokens = asyncio.run(run())
    assert prompt_tokens > 0
    assert (True, prompt_tokens) in trace.tokens()
    assert [count for is_reply, count in trace.tokens() if not is_reply] == server.served


@pytest.mark.parametrize("entry_point", ["run", "run_stream"])
def test_fallback_after_a_provider_that_failed(server: _Server, trace: _Trace, entry_point: str) -> None:
    server.statuses = [503]
    trace.start("openai")
    agent = _agent(FallbackModel(_model("openai", server), _model("openai", server)))

    assert ENTRY_POINTS[entry_point](agent) == "Hello"

    assert trace.tokens() == [(False, server.served[0])]


@pytest.mark.parametrize("is_traced", [True, False], ids=["traced", "untraced"])
def test_rejected_output_is_counted_with_the_retry(server: _Server, trace: _Trace, is_traced: bool) -> None:
    trace.start(*["openai"] if is_traced else [])
    agent = _agent(_model("openai", server))
    outputs: List[str] = []

    @agent.output_validator
    def reject_first(output: str) -> str:
        outputs.append(output)
        if len(outputs) == 1:
            raise pydantic_ai.ModelRetry("again")
        return output

    asyncio.run(_run(agent))

    assert len(server.served) == 2
    assert trace.tokens() == [(not is_traced, count) for count in server.served]


def test_fallback_to_a_provider_that_is_not_traced(server: _Server, trace: _Trace) -> None:
    server.statuses = [503]
    trace.start("openai")
    agent = pydantic_ai.Agent(FallbackModel(_model("openai", server), _untraced_model(1000)))

    asyncio.run(_run(agent))

    assert trace.tokens() == [(True, 1000)]


@pytest.mark.parametrize("is_child_traced", [True, False], ids=["traced_child", "untraced_child"])
def test_agent_called_by_a_tool(server: _Server, trace: _Trace, is_child_traced: bool) -> None:
    server.tools = [] if is_child_traced else ["ask"]
    trace.start("openai")
    child_model, parent_model = _model("openai", server), _untraced_model(1000, "ask", 2000)
    if not is_child_traced:
        child_model, parent_model = _untraced_model(1000), child_model
    child, parent = pydantic_ai.Agent(child_model), pydantic_ai.Agent(parent_model)

    @parent.tool
    async def ask(ctx: pydantic_ai.RunContext) -> str:
        return (await child.run("hi", usage=ctx.usage)).output

    asyncio.run(_run(parent))

    untraced = [1000, 2000] if is_child_traced else [1000]
    assert trace.tokens() == [*((False, count) for count in server.served), *((True, count) for count in untraced)]


def test_runs_at_the_same_time(server: _Server, trace: _Trace) -> None:
    trace.start("openai")
    traced = _agent(_model("openai", server))

    async def run() -> None:
        untraced = [pydantic_ai.Agent(_untraced_model(1000 + number)) for number in range(10)]
        await asyncio.gather(*(_run(agent) for agent in [*untraced, *[traced] * 10]))

    asyncio.run(run())

    expected = [(False, count) for count in server.served] + [(True, 1000 + number) for number in range(10)]
    assert trace.tokens() == sorted(expected, key=lambda item: item[1])
    assert len(server.served) == 10


EXCLUSIONS = {
    "nothing": (frozenset(), "provider"),
    "provider": (frozenset({InstrumentSet.OPENAI}), "reply"),
    "pydantic_ai": (frozenset({InstrumentSet.PYDANTIC_AI}), "provider"),
    "both": (frozenset({InstrumentSet.OPENAI, InstrumentSet.PYDANTIC_AI}), None),
    "all": (frozenset({InstrumentSet.ALL}), None),
}


@pytest.mark.parametrize("excluded", EXCLUSIONS)
@pytest.mark.parametrize("entry_point", ["run", "run_sync", "iter", "run_stream"])
def test_only_the_excluded_instrumentations_lose_the_tokens(
    server: _Server, trace: _Trace, entry_point: str, excluded: str
) -> None:
    instruments, owner = EXCLUSIONS[excluded]
    trace.start("openai", cost_excluded=instruments)
    ENTRY_POINTS[entry_point](_agent(_model("openai", server)))

    assert len(server.served) == 1
    assert trace.tokens() == ([] if owner is None else [(owner == "reply", server.served[0])])


def test_provider_span_that_is_not_exported(server: _Server, trace: _Trace) -> None:
    trace.start("openai", blocked=("openai.*",))
    ENTRY_POINTS["run"](_agent(_model("openai", server)))

    assert trace.tokens() == [(True, server.served[0])]


def test_provider_span_that_the_application_blocks_for_one_run(server: _Server, trace: _Trace) -> None:
    trace.start("openai")
    with SpanWrapper("job", {"netra.local_blocked_spans": ["openai.*"]}):
        ENTRY_POINTS["run_sync"](_agent(_model("openai", server)))

    assert trace.tokens() == [(True, server.served[0])]


def test_model_that_runs_another_agent(trace: _Trace) -> None:
    """Both replies have tokens of their own."""
    trace.start()
    inner = pydantic_ai.Agent(_untraced_model(1000))

    async def reply(*args: Any) -> ModelResponse:
        text = (await inner.run("hi")).output
        return ModelResponse(parts=[TextPart(text)], usage=RequestUsage(input_tokens=2000, output_tokens=1))

    asyncio.run(_run(pydantic_ai.Agent(FunctionModel(reply))))

    assert trace.tokens() == [(True, 1000), (True, 2000)]


def test_reply_given_by_the_application_after_one_of_a_provider(server: _Server, trace: _Trace) -> None:
    capabilities = pytest.importorskip("pydantic_ai.capabilities")
    given = ModelResponse(parts=[TextPart("Hello")], usage=RequestUsage(input_tokens=1000, output_tokens=1))

    class Answer(capabilities.AbstractCapability):  # type: ignore[misc]
        async def before_model_request(self, ctx: Any, request_context: Any) -> Any:
            if ctx.run_step > 1:
                raise pydantic_ai.exceptions.SkipModelRequest(given)
            return request_context

    server.tools = ["look_up"]
    trace.start("openai")
    agent = pydantic_ai.Agent(_model("openai", server), capabilities=[Answer()])
    agent.tool_plain(name="look_up")(lambda: "found")

    asyncio.run(_run(agent))

    assert trace.tokens() == [(False, server.served[0]), (True, 1000)]


@pytest.mark.parametrize(
    "excluded, expected",
    [
        ("nothing", [(True, 1000)]),
        ("provider", [(True, 1000)]),
        ("pydantic_ai", [(False, 100)]),
        ("both", []),
        ("all", []),
    ],
)
def test_provider_span_that_ends_after_the_reply(
    trace: _Trace, excluded: str, expected: List[Tuple[bool, int]]
) -> None:
    trace.start(cost_excluded=EXCLUSIONS[excluded][0])
    spans = []

    def reply(*args: Any) -> ModelResponse:
        spans.append(trace.tracer.start_span("provider.chat"))
        return ModelResponse(parts=[TextPart("Hello")], usage=RequestUsage(input_tokens=1000, output_tokens=1))

    asyncio.run(_run(pydantic_ai.Agent(FunctionModel(reply))))
    spans[0].set_attribute("gen_ai.usage.prompt_tokens", 100)
    spans[0].end()

    assert trace.tokens() == expected


@pytest.mark.parametrize("is_failing", [False, True], ids=["returns", "raises"])
def test_worker_started_during_a_model_call_keeps_the_tokens_of_its_later_calls(
    server: _Server, trace: _Trace, is_failing: bool
) -> None:
    trace.start("openai")
    client = _model("openai", server).client

    async def run() -> None:
        jobs: asyncio.Queue[int] = asyncio.Queue()
        workers = []

        async def work() -> None:
            for _ in range(3):
                await jobs.get()
                await client.chat.completions.create(model="m-1", messages=[{"role": "user", "content": "hi"}])

        async def reply(*args: Any) -> ModelResponse:
            workers.append(asyncio.create_task(work()))
            if is_failing:
                raise ConnectionError("model is down")
            return ModelResponse(parts=[TextPart("Hello")], usage=RequestUsage(input_tokens=1000, output_tokens=1))

        try:
            await _run(pydantic_ai.Agent(FunctionModel(reply)))
        except ConnectionError:
            assert is_failing
        for job in range(3):
            jobs.put_nowait(job)
        await workers[0]

    asyncio.run(run())

    assert len(server.served) == 3
    expected = [(False, count) for count in server.served]
    assert trace.tokens() == (expected if is_failing else [*expected, (True, 1000)])


def test_reply_without_tokens_leaves_them_to_a_provider_span_that_ends_later(trace: _Trace) -> None:
    trace.start()
    spans = []

    def reply(*args: Any) -> ModelResponse:
        spans.append(trace.tracer.start_span("provider.chat"))
        return ModelResponse(parts=[TextPart("Hello")], usage=RequestUsage(details={"other": 1}))

    asyncio.run(_run(pydantic_ai.Agent(FunctionModel(reply))))
    spans[0].set_attribute("gen_ai.usage.prompt_tokens", 100)
    spans[0].end()

    assert trace.tokens() == [(False, 100)]


def test_provider_span_without_usage(server: _Server, trace: _Trace) -> None:
    """The reply has no tokens either, because Pydantic AI has them from the same stream."""
    server.has_usage = False
    trace.start("openai")

    assert ENTRY_POINTS["run_stream"](_agent(_model("openai", server))) == "Hello"
    assert trace.tokens() == []


@pytest.mark.parametrize("provider", ["openai", "groq", "google", "mistral", "bedrock"])
def test_stream_left_early_is_not_counted_twice(server: _Server, trace: _Trace, provider: str) -> None:
    trace.start(provider)
    agent = _agent(_model(provider, server))

    async def run() -> None:
        async with agent.run_stream("hi") as result:
            async for _ in result.stream_output(debounce_by=None):
                break

    asyncio.run(run())
    gc.collect()

    assert len(trace.tokens()) <= 1
