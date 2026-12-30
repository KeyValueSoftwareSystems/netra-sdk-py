"""The LLM instrumentations against the real provider SDKs, answered by a server on this machine.

Each test is skipped unless its SDK is installed.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

# Instrumentors are process-wide singletons, so they share one tracer provider.
_EXPORTER = InMemorySpanExporter()
_PROVIDER = TracerProvider()
_PROVIDER.add_span_processor(SimpleSpanProcessor(_EXPORTER))

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    _EXPORTER.clear()
    return _EXPORTER


def _only_span(exporter: InMemorySpanExporter, name: str) -> Any:
    spans = [span for span in exporter.get_finished_spans() if span.name == name]
    assert len(spans) == 1, [span.name for span in exporter.get_finished_spans()]
    return spans[0]


def _has_exception(span: Any) -> bool:
    return any(event.name == "exception" for event in span.events)


def _output(span: Any) -> List[Dict[str, Any]]:
    return list(json.loads(span.attributes["output"]))


class Reply(NamedTuple):
    """What the fake provider answers: a JSON body, or server-sent events."""

    body: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = []
    is_dropped: bool = False  # close the connection in the middle of the stream


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    answer: Callable[[Dict[str, Any]], Reply]

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        reply = type(self).answer(request)
        self.send_response(200)
        if reply.body is not None:
            body = json.dumps(reply.body).encode()
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for event in reply.events:
            name = f"event: {event['type']}\n" if "type" in event else ""
            self._write_chunk(f"{name}data: {json.dumps(event)}\n\n")
        if reply.is_dropped:
            self.close_connection = True
            return
        self._write_chunk("data: [DONE]\n\n")
        self._write_chunk("")

    def _write_chunk(self, text: str) -> None:
        self.wfile.write(f"{len(text.encode()):x}\r\n{text}\r\n".encode())

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def server() -> Iterator[Any]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def base_url(server: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(_Handler, "answer", staticmethod(_answer), raising=False)
    return f"http://127.0.0.1:{server.server_port}"


def _drop_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = Reply(events=CHAT_CHUNKS[:1], is_dropped=True)
    monkeypatch.setattr(_Handler, "answer", staticmethod(lambda request: reply))


def _chat_chunk(delta: Dict[str, Any], finish_reason: Optional[str] = None) -> Dict[str, Any]:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m-1", "choices": [choice]}


def _tool_delta(index: int, call_id: str, name: str) -> Dict[str, Any]:
    function = {"name": name, "arguments": "{}"}
    return {"tool_calls": [{"index": index, "id": call_id, "type": "function", "function": function}]}


CHAT_CHUNKS = [
    _chat_chunk({"role": "assistant", "content": "Hel"}),
    _chat_chunk({"content": "lo"}),
    _chat_chunk(_tool_delta(0, "call_a", "get")),
    _chat_chunk(_tool_delta(1, "call_b", "put")),
    _chat_chunk({}, finish_reason="tool_calls"),
]
CHAT_OUTPUT = [
    {"role": "assistant", "content": "Hello"},
    {"role": "assistant", "content": json.dumps({"name": "get", "arguments": "{}"}), "tool_call_id": "call_a"},
    {
        "role": "assistant",
        "content": json.dumps({"name": "put", "arguments": "{}"}),
        "tool_call_id": "call_b",
        "finish_reason": "tool_calls",
    },
]


# Each entry makes the streaming chat call of one SDK. LiteLLM sends it through the OpenAI SDK.
def _openai_chat(is_async: bool, base_url: str) -> Any:
    openai = pytest.importorskip("openai")
    from netra.instrumentation.libraries.openai import NetraOpenAIInstrumentor

    NetraOpenAIInstrumentor().instrument(tracer_provider=_PROVIDER)
    client = (openai.AsyncOpenAI if is_async else openai.OpenAI)(base_url=base_url, api_key="fake", max_retries=0)
    return client.chat.completions.create(model="m-1", messages=MESSAGES, stream=True)


def _groq_chat(is_async: bool, base_url: str) -> Any:
    groq = pytest.importorskip("groq")
    from netra.instrumentation.libraries.groq import NetraGroqInstrumentor

    NetraGroqInstrumentor().instrument(tracer_provider=_PROVIDER)
    client = (groq.AsyncGroq if is_async else groq.Groq)(base_url=base_url, api_key="fake", max_retries=0)
    return client.chat.completions.create(model="m-1", messages=MESSAGES, stream=True)


def _cerebras_chat(is_async: bool, base_url: str) -> Any:
    cerebras = pytest.importorskip("cerebras.cloud.sdk")
    from netra.instrumentation.libraries.cerebras import NetraCerebrasInstrumentor

    NetraCerebrasInstrumentor().instrument(tracer_provider=_PROVIDER)
    client_class = cerebras.AsyncCerebras if is_async else cerebras.Cerebras
    client = client_class(base_url=base_url, api_key="fake", max_retries=0, warm_tcp_connection=False)
    return client.chat.completions.create(model="m-1", messages=MESSAGES, stream=True)


def _litellm() -> Any:
    litellm = pytest.importorskip("litellm")
    from netra.instrumentation.libraries.litellm import LiteLLMInstrumentor

    LiteLLMInstrumentor().instrument(tracer_provider=_PROVIDER)
    return litellm


def _litellm_chat(is_async: bool, base_url: str) -> Any:
    litellm = _litellm()
    complete = litellm.acompletion if is_async else litellm.completion
    return complete(model="openai/m-1", messages=MESSAGES, stream=True, api_base=base_url, api_key="fake")


CHATS = [
    pytest.param(_openai_chat, "openai.chat", id="openai"),
    pytest.param(_groq_chat, "groq.chat", id="groq"),
    pytest.param(_cerebras_chat, "cerebras.chat.completions", id="cerebras"),
    pytest.param(_litellm_chat, "litellm.completion", id="litellm"),
]
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def _read(is_async: bool, opened: Any, limit: Optional[int] = None) -> List[Any]:
    """Read ``limit`` chunks of a stream, or all, and drop it."""

    async def run() -> List[Any]:
        stream = await opened if hasattr(opened, "__await__") else opened
        chunks: List[Any] = []
        async for chunk in stream:
            chunks.append(chunk)
            if len(chunks) == limit:
                break
        return chunks

    if is_async:
        return asyncio.run(run())
    chunks: List[Any] = []
    for chunk in opened:
        chunks.append(chunk)
        if len(chunks) == limit:
            break
    return chunks


@pytest.mark.parametrize("chat,span_name", CHATS)
@sync_and_async
class TestChatStreams:
    def test_read_to_the_end(self, chat: Any, span_name: str, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, chat(is_async, base_url))

        span = _only_span(exporter, span_name)
        assert span.status.status_code == StatusCode.OK
        assert _output(span) == CHAT_OUTPUT

    def test_stopped_early(self, chat: Any, span_name: str, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, chat(is_async, base_url), limit=1)

        span = _only_span(exporter, span_name)
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes["netra.entity.cancelled"] is True

    def test_connection_dropped(
        self, chat: Any, span_name: str, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _drop_connection(monkeypatch)

        with pytest.raises(Exception, match="peer closed connection|not completed"):
            _read(is_async, chat(is_async, base_url))

        span = _only_span(exporter, span_name)
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)


RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": "gpt-x",
    "output": [
        {"type": "reasoning", "id": "r1", "summary": []},
        {
            "type": "function_call",
            "id": "f1",
            "call_id": "call_a",
            "name": "get",
            "arguments": "{}",
            "status": "completed",
        },
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 3,
        "output_tokens": 1,
        "total_tokens": 4,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
RESPONSE_OUTPUT = [
    {"role": "assistant", "content": json.dumps({"name": "get", "arguments": "{}"}), "tool_call_id": "call_a"}
]


def _answer(request: Dict[str, Any]) -> Reply:
    if "messages" in request:
        return Reply(events=CHAT_CHUNKS)
    if not request.get("stream"):
        return Reply(body=RESPONSE)
    created = {"type": "response.created", "response": {**RESPONSE, "status": "in_progress", "output": []}}
    completed = {"type": "response.completed", "response": RESPONSE}
    return Reply(events=[{**created, "sequence_number": 0}, {**completed, "sequence_number": 1}])


@pytest.fixture
def openai_client(is_async: bool, base_url: str) -> Any:
    openai = pytest.importorskip("openai")
    from netra.instrumentation.libraries.openai import NetraOpenAIInstrumentor

    NetraOpenAIInstrumentor().instrument(tracer_provider=_PROVIDER)
    client_class = openai.AsyncOpenAI if is_async else openai.OpenAI
    return client_class(base_url=base_url, api_key="fake", max_retries=0)


@pytest.mark.parametrize("streaming", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("value", ["NOT_GIVEN", "omit", "object", "dict"])
@sync_and_async
def test_openai_reasoning_values(
    openai_client: Any, value: str, streaming: bool, is_async: bool, exporter: Any
) -> None:
    import openai
    from openai.types.shared import Reasoning

    values = {"object": Reasoning(effort="low"), "dict": {"effort": "low"}}
    reasoning = values.get(value) or getattr(openai, value)
    result = openai_client.responses.create(model="gpt-x", input="hi", reasoning=reasoning, stream=streaming)
    if streaming:
        _read(is_async, result)
    elif is_async:
        asyncio.run(_await(result))

    span = _only_span(exporter, "openai.response")
    assert span.status.status_code == StatusCode.OK
    assert _output(span) == RESPONSE_OUTPUT
    recorded = span.attributes.get("llm.request.reasoning_effort")
    assert recorded == (json.dumps({"effort": "low"}) if value in values else None)


async def _await(result: Any) -> Any:
    return await result


@pytest.mark.parametrize("is_async", [False])
class TestOpenAIStreamObject:
    """What applications do with OpenAI's stream object still works."""

    def test_chat_stream_helper(self, openai_client: Any, exporter: Any) -> None:
        with openai_client.chat.completions.stream(model="m-1", messages=MESSAGES) as stream:
            completion = stream.get_final_completion()

        assert completion.choices[0].message.content == "Hello"
        assert _output(_only_span(exporter, "openai.chat")) == CHAT_OUTPUT

    def test_responses_stream_helper(self, openai_client: Any, exporter: Any) -> None:
        with openai_client.responses.stream(model="gpt-x", input="hi") as stream:
            response = stream.get_final_response()

        assert response.id == "resp_1"
        assert _output(_only_span(exporter, "openai.response")) == RESPONSE_OUTPUT

    def test_attributes_and_type(self, openai_client: Any, exporter: Any) -> None:
        import openai

        stream = openai_client.chat.completions.create(model="m-1", messages=MESSAGES, stream=True)

        assert isinstance(stream, openai.Stream)
        assert stream.response.status_code == 200
        with stream as entered:
            next(entered)
        assert stream.response.is_closed

    def test_raw_response(self, openai_client: Any, exporter: Any) -> None:
        raw = openai_client.responses.with_raw_response.create(model="gpt-x", input="hi", stream=True)

        assert len(list(raw.parse())) == 2
        assert _only_span(exporter, "openai.response").status.status_code == StatusCode.OK


@sync_and_async
def test_litellm_responses_stream_with_reasoning_and_tool_call(is_async: bool, base_url: str, exporter: Any) -> None:
    litellm = _litellm()
    pytest.importorskip("mcp")  # LiteLLM's Responses API needs it
    call = litellm.aresponses if is_async else litellm.responses
    events = _read(is_async, call(model="openai/gpt-4o", input="hi", stream=True, api_key="fake", api_base=base_url))

    assert len(events) == 2
    span = _only_span(exporter, "litellm.responses")
    assert span.status.status_code == StatusCode.OK
    assert _output(span) == RESPONSE_OUTPUT
