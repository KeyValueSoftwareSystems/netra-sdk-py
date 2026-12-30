"""The LLM and speech instrumentations against the real provider SDKs, answered by a server on this machine.

Each test is skipped unless its SDK is installed.
"""

import asyncio
import gc
import inspect
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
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

pytestmark = pytest.mark.usefixtures("loopback_only")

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
    """What the fake provider answers: a JSON body, server-sent events or audio."""

    body: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = []
    audio: List[str] = []
    is_dropped: bool = False  # close the connection in the middle of the stream
    end: str = "data: [DONE]\n\n"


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
        self.send_header("content-type", "audio/mpeg" if reply.audio else "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        for chunk in reply.audio:
            self._write_chunk(chunk)
        for event in reply.events:
            name = f"event: {event['type']}\n" if "type" in event else ""
            self._write_chunk(f"{name}data: {json.dumps(event)}\n\n")
        if reply.is_dropped:
            self.close_connection = True
            return
        if reply.end:
            self._write_chunk(reply.end)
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


def _set_reply(monkeypatch: pytest.MonkeyPatch, reply: Reply) -> None:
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
    # LiteLLM downloads its price list on import otherwise
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm = pytest.importorskip("litellm")
    from netra.instrumentation.libraries.litellm import LiteLLMInstrumentor

    LiteLLMInstrumentor().instrument(tracer_provider=_PROVIDER)
    return litellm


def _litellm_chat(is_async: bool, base_url: str) -> Any:
    litellm = _litellm()
    complete = litellm.acompletion if is_async else litellm.completion
    return complete(model="openai/m-1", messages=MESSAGES, stream=True, api_base=base_url, api_key="fake")


_GEMINI_CLIENTS: List[Any] = []  # a client that is dropped closes the streams it opened


def _gemini_chat(is_async: bool, base_url: str) -> Any:
    genai = pytest.importorskip("google.genai")
    from netra.instrumentation.libraries.google_genai import NetraGoogleGenAiInstrumentor

    NetraGoogleGenAiInstrumentor().instrument(tracer_provider=_PROVIDER)
    client = genai.Client(api_key="fake", http_options={"base_url": base_url})
    _GEMINI_CLIENTS.append(client)
    models = client.aio.models if is_async else client.models
    return models.generate_content_stream(model="m-1", contents="hi")


def _mistral_client(base_url: str) -> Any:
    pytest.importorskip("mistralai")
    try:
        from mistralai.client import Mistral  # type: ignore[attr-defined, unused-ignore]
    except ImportError:
        from mistralai import Mistral  # type: ignore[attr-defined, no-redef, unused-ignore]
    from netra.instrumentation.libraries.mistralai import MistralAiInstrumentor

    MistralAiInstrumentor().instrument(tracer_provider=_PROVIDER)
    return Mistral(api_key="fake", server_url=base_url)


def _mistral_chat(is_async: bool, base_url: str) -> Any:
    chat = _mistral_client(base_url).chat
    return (chat.stream_async if is_async else chat.stream)(model="m-1", messages=MESSAGES)


def _cohere_client(is_async: bool, base_url: str) -> Any:
    cohere = pytest.importorskip("cohere")
    if not hasattr(cohere, "ClientV2"):
        pytest.skip("this version has only the v1 client, which is not traced")
    from netra.instrumentation.libraries.cohere import CohereInstrumentor

    CohereInstrumentor().instrument(tracer_provider=_PROVIDER)
    return (cohere.AsyncClientV2 if is_async else cohere.ClientV2)(api_key="fake", base_url=base_url)


def _cohere_chat(is_async: bool, base_url: str) -> Any:
    return _cohere_client(is_async, base_url).chat_stream(model="m-1", messages=MESSAGES)


MISTRAL_CHUNKS = [*CHAT_CHUNKS[:2], _chat_chunk({"content": ""}, finish_reason="stop")]


def _gemini_chunk(part: Dict[str, Any], **candidate: Any) -> Dict[str, Any]:
    return {"candidates": [{"index": 0, "content": {"role": "model", "parts": [part]}, **candidate}]}


GEMINI_CHUNKS = [
    _gemini_chunk({"text": "Hel"}),
    _gemini_chunk({"text": "lo"}),
    _gemini_chunk({"functionCall": {"name": "get", "args": {"a": 1}}}, finishReason="STOP"),
]
GEMINI_OUTPUT = [
    {"role": "assistant", "content": "Hello"},
    {"role": "assistant", "content": json.dumps({"name": "get", "arguments": {"a": 1}})},
]


def _cohere_text(text: str) -> Dict[str, Any]:
    return {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": text}}}}


COHERE_USAGE = {"billed_units": {"input_tokens": 3, "output_tokens": 2}}
COHERE_EVENTS = [
    {"type": "message-start", "id": "c1", "delta": {"message": {"role": "assistant"}}},
    _cohere_text("Hel"),
    _cohere_text("lo"),
    {"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": COHERE_USAGE}},
]


class Chat(NamedTuple):
    """The streaming chat call of one SDK, what the server answers and what is recorded."""

    call: Callable[[bool, str], Any]
    span_names: List[str]  # of the sync and of the async call
    events: List[Dict[str, Any]] = CHAT_CHUNKS
    output: List[Dict[str, Any]] = CHAT_OUTPUT
    end: str = Reply().end


CHATS = [
    pytest.param(Chat(_openai_chat, ["openai.chat"] * 2), id="openai"),
    pytest.param(Chat(_groq_chat, ["groq.chat"] * 2), id="groq"),
    pytest.param(Chat(_cerebras_chat, ["cerebras.chat.completions"] * 2), id="cerebras"),
    pytest.param(Chat(_litellm_chat, ["litellm.completion"] * 2), id="litellm"),
    pytest.param(
        Chat(_gemini_chat, ["genai.generate_content_stream"] * 2, GEMINI_CHUNKS, GEMINI_OUTPUT, end=""),
        id="google-genai",
    ),
    pytest.param(
        Chat(
            _mistral_chat,
            ["mistralai.chat.stream", "mistralai.chat.stream_async"],
            MISTRAL_CHUNKS,
            [{"role": "assistant", "content": "Hello", "finish_reason": "stop"}],
        ),
        id="mistral",
    ),
    pytest.param(
        Chat(
            _cohere_chat,
            ["cohere.chat_stream", "cohere.async.chat_stream"],
            COHERE_EVENTS,
            [{"role": "assistant", "content": "Hello"}],
        ),
        id="cohere",
    ),
]
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def _read(is_async: bool, opened: Any, limit: Optional[int] = None) -> List[Any]:
    """Read ``limit`` chunks of a stream, or all, and drop it."""

    async def run() -> List[Any]:
        nonlocal opened
        stream = await opened if hasattr(opened, "__await__") else opened
        opened = None  # the frame may outlive this call, in the traceback of an error that asyncio logs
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


@pytest.mark.parametrize("chat", CHATS)
@sync_and_async
class TestChatStreams:
    @pytest.fixture(autouse=True)
    def reply(self, chat: Chat, base_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_reply(monkeypatch, Reply(events=chat.events, end=chat.end))

    def test_read_to_the_end(self, chat: Chat, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, chat.call(is_async, base_url))

        span = _only_span(exporter, chat.span_names[is_async])
        assert span.status.status_code == StatusCode.OK
        assert _output(span) == chat.output

    def test_stopped_early(self, chat: Chat, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, chat.call(is_async, base_url), limit=1)
        gc.collect()

        span = _only_span(exporter, chat.span_names[is_async])
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes["netra.entity.cancelled"] is True

    def test_connection_dropped(
        self, chat: Chat, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_reply(monkeypatch, Reply(events=chat.events[:1], is_dropped=True))

        with pytest.raises(Exception, match="peer closed connection|not completed"):
            _read(is_async, chat.call(is_async, base_url))

        span = _only_span(exporter, chat.span_names[is_async])
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)


@sync_and_async
def test_mistral_tool_calls_with_the_same_index(
    is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _mistral_client(base_url)
    if version("mistralai") == "1.0.0":
        pytest.skip("mistralai 1.0.0 cannot parse streamed tool calls")
    tool_calls = [_tool_delta(0, call_id, name)["tool_calls"][0] for call_id, name in (("a", "get"), ("b", "put"))]
    chunks = [CHAT_CHUNKS[0], CHAT_CHUNKS[1], _chat_chunk({"tool_calls": tool_calls}, finish_reason="tool_calls")]
    _set_reply(monkeypatch, Reply(events=chunks))
    call = client.chat.stream_async if is_async else client.chat.stream
    _read(is_async, call(model="m-1", messages=MESSAGES))

    span = _only_span(exporter, "mistralai.chat.stream_async" if is_async else "mistralai.chat.stream")
    text, *calls = _output(span)
    assert text == {"role": "assistant", "content": "Hello"}
    assert [(json.loads(entry["content"])["name"], entry["tool_call_id"]) for entry in calls] == [
        ("get", "a"),
        ("put", "b"),
    ]
    assert calls[-1]["finish_reason"] == "tool_calls"


@sync_and_async
class TestChatWithoutStream:
    """Calls to SDKs whose client moved, or whose supported versions changed."""

    def _run(self, is_async: bool, result: Any) -> None:
        if is_async:
            asyncio.run(_await(result))

    def test_mistral(self, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        choice = {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        body = {"id": "c1", "object": "chat", "created": 0, "model": "m-1", "choices": [choice], "usage": usage}
        chat = _mistral_client(base_url).chat
        _set_reply(monkeypatch, Reply(body=body))
        self._run(is_async, (chat.complete_async if is_async else chat.complete)(model="m-1", messages=MESSAGES))

        span = _only_span(exporter, "mistralai.chat.complete_async" if is_async else "mistralai.chat.complete")
        assert span.status.status_code == StatusCode.OK
        assert _output(span) == [{"role": "assistant", "content": "Hello", "finish_reason": "stop"}]
        assert span.attributes["gen_ai.usage.prompt_tokens"] == 3

    def test_cohere(self, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        message = {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}
        body = {"id": "c1", "finish_reason": "COMPLETE", "message": message, "usage": COHERE_USAGE}
        client = _cohere_client(is_async, base_url)
        _set_reply(monkeypatch, Reply(body=body))
        self._run(is_async, client.chat(model="m-1", messages=MESSAGES))

        span = _only_span(exporter, "cohere.async.chat" if is_async else "cohere.chat")
        assert span.status.status_code == StatusCode.OK
        assert _output(span) == [{"role": "assistant", "content": "Hello"}]
        assert span.attributes["gen_ai.usage.prompt_tokens"] == 3

    @pytest.mark.parametrize("is_content_on", [True, False], ids=["content_on", "content_off"])
    def test_cohere_reply_with_tool_calls_only(
        self, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch, is_content_on: bool
    ) -> None:
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(is_content_on).lower())
        call = {"id": "call_a", "type": "function", "function": {"name": "get", "arguments": "{}"}}
        message = {"role": "assistant", "tool_calls": [call]}
        body = {"id": "c1", "finish_reason": "TOOL_CALL", "message": message, "usage": COHERE_USAGE}
        client = _cohere_client(is_async, base_url)
        _set_reply(monkeypatch, Reply(body=body))
        self._run(is_async, client.chat(model="m-1", messages=MESSAGES))

        span = _only_span(exporter, "cohere.async.chat" if is_async else "cohere.chat")
        assert span.attributes["gen_ai.response.id"] == "c1"
        assert span.attributes["gen_ai.usage.prompt_tokens"] == 3
        assert span.attributes["gen_ai.usage.completion_tokens"] == 2

    def test_cohere_rerank(self, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The results of the v2 API have no ``document``."""
        client = _cohere_client(is_async, base_url)
        _set_reply(monkeypatch, Reply(body={"id": "r1", "results": [{"index": 1, "relevance_score": 0.9}]}))
        self._run(is_async, client.rerank(model="m-1", query="q", documents=["doc a", "doc b"]))

        span = _only_span(exporter, "cohere.async.rerank" if is_async else "cohere.rerank")
        assert span.attributes["gen_ai.response.id"] == "r1"
        assert _output(span) == [{"role": "assistant", "content": "Doc 1, Score: 0.9"}]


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

    def test_first_token_of_a_raw_response_is_not_recorded(self, openai_client: Any, exporter: Any) -> None:
        """Netra sees the headers only: the application reads the tokens itself."""
        create = openai_client.chat.completions.with_raw_response.create
        assert len(list(create(model="m-1", messages=MESSAGES, stream=True).parse())) == len(CHAT_CHUNKS)

        attributes = _only_span(exporter, "openai.chat").attributes
        assert [name for name in attributes if "first_token" in name] == []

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


@pytest.mark.parametrize("ending", ["app_raises", "stopped_early", "read"])
@pytest.mark.parametrize("api", ["chat", "responses"])
@sync_and_async
def test_openai_stream_helper_outcome(
    openai_client: Any, is_async: bool, api: str, ending: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The outcome is known when the ``with`` block is left, not only when the stream is garbage collected."""
    if api == "chat":
        call, name = lambda: openai_client.chat.completions.stream(model="m-1", messages=MESSAGES), "openai.chat"
    else:
        call, name = lambda: openai_client.responses.stream(model="gpt-x", input="hi"), "openai.response"
    is_read = ending == "read"

    async def aread(kept: List[Any]) -> None:
        async with call() as stream:
            kept.append(stream)
            async for _ in stream:
                if ending == "app_raises":
                    raise ValueError("app failed")
                if not is_read:
                    break

    def read(kept: List[Any]) -> None:
        with call() as stream:
            kept.append(stream)
            for _ in stream:
                if ending == "app_raises":
                    raise ValueError("app failed")
                if not is_read:
                    break

    kept: List[Any] = []  # so that garbage collection doesn't end the span
    try:
        asyncio.run(aread(kept)) if is_async else read(kept)
    except ValueError as e:
        assert ending == "app_raises" and str(e) == "app failed"

    span = _only_span(exporter, name)
    status = {"app_raises": StatusCode.ERROR, "stopped_early": StatusCode.UNSET, "read": StatusCode.OK}[ending]
    assert span.status.status_code == status
    assert _has_exception(span) is (ending == "app_raises")
    assert ("netra.entity.cancelled" in span.attributes) is (ending == "stopped_early")


def test_openai_uninstrument_restores_the_stream_helpers() -> None:
    chat = pytest.importorskip("openai.lib.streaming.chat")
    from netra.instrumentation.libraries.openai import NetraOpenAIInstrumentor

    NetraOpenAIInstrumentor().instrument(tracer_provider=_PROVIDER)
    assert hasattr(chat.ChatCompletionStreamManager.__exit__, "__wrapped__")
    NetraOpenAIInstrumentor().uninstrument()
    try:
        assert not hasattr(chat.ChatCompletionStreamManager.__exit__, "__wrapped__")
        assert not hasattr(chat.AsyncChatCompletionStreamManager.__aexit__, "__wrapped__")
    finally:
        NetraOpenAIInstrumentor().instrument(tracer_provider=_PROVIDER)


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


AUDIO = ["audio 1" * 1000, "audio 2" * 1000]


# Each entry makes the streaming text-to-speech call of one SDK.
def _elevenlabs_client(is_async: bool, base_url: str) -> Any:
    client = pytest.importorskip("elevenlabs.client")
    from netra.instrumentation.libraries.elevenlabs import NetraElevenlabsInstrumentor

    NetraElevenlabsInstrumentor().instrument(tracer_provider=_PROVIDER)
    return (client.AsyncElevenLabs if is_async else client.ElevenLabs)(api_key="fake", base_url=base_url)


def _elevenlabs_convert(is_async: bool, base_url: str) -> Any:
    return _elevenlabs_client(is_async, base_url).text_to_speech.convert("voice", text="hi")


def _elevenlabs_stream(is_async: bool, base_url: str) -> Any:
    return _elevenlabs_client(is_async, base_url).text_to_speech.stream("voice", text="hi")


def _deepgram_generate(is_async: bool, base_url: str) -> Any:
    deepgram = pytest.importorskip("deepgram")
    from deepgram.environment import DeepgramClientEnvironment

    from netra.instrumentation.libraries.deepgram import NetraDeepgramInstrumentor

    NetraDeepgramInstrumentor().instrument(tracer_provider=_PROVIDER)
    urls = {name: base_url for name in inspect.signature(DeepgramClientEnvironment).parameters}
    client_class = deepgram.AsyncDeepgramClient if is_async else deepgram.DeepgramClient
    client = client_class(api_key="fake", environment=DeepgramClientEnvironment(**urls))
    return client.speak.v1.audio.generate(text="hi")


SPEECH_CALLS = [
    pytest.param(_elevenlabs_convert, "elevenlabs.create_speech", id="elevenlabs-convert"),
    pytest.param(_elevenlabs_stream, "elevenlabs.create_speech_stream", id="elevenlabs-stream"),
    pytest.param(_deepgram_generate, "deepgram.generate", id="deepgram"),
]


@pytest.mark.parametrize("call,span_name", SPEECH_CALLS)
@sync_and_async
class TestSpeechStreams:
    def test_read_to_the_end(
        self, call: Any, span_name: str, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_reply(monkeypatch, Reply(audio=AUDIO, end=""))

        assert b"".join(_read(is_async, call(is_async, base_url))).decode() == "".join(AUDIO)
        assert _only_span(exporter, span_name).status.status_code == StatusCode.OK

    def test_stopped_early(
        self, call: Any, span_name: str, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_reply(monkeypatch, Reply(audio=AUDIO, end=""))
        _read(is_async, call(is_async, base_url), limit=1)
        gc.collect()

        span = _only_span(exporter, span_name)
        assert span.status.status_code == StatusCode.UNSET
        assert span.attributes["netra.entity.cancelled"] is True

    def test_connection_dropped(
        self, call: Any, span_name: str, is_async: bool, base_url: str, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_reply(monkeypatch, Reply(audio=AUDIO[:1], is_dropped=True))

        with pytest.raises(Exception, match="peer closed connection|not completed"):
            _read(is_async, call(is_async, base_url))

        span = _only_span(exporter, span_name)
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)


@sync_and_async
class TestSpeechAttributes:
    """What Netra recorded on these spans before the calls were traced as streams."""

    @pytest.fixture(autouse=True)
    def reply(self, base_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
        _set_reply(monkeypatch, Reply(audio=AUDIO, end=""))

    def test_deepgram_span_type(self, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, _deepgram_generate(is_async, base_url))

        assert _only_span(exporter, "deepgram.generate").attributes["netra.span.type"] == "GENERATION"

    def test_elevenlabs_duration(self, is_async: bool, base_url: str, exporter: Any) -> None:
        _read(is_async, _elevenlabs_convert(is_async, base_url))

        name = "gen_ai.response.duration" if is_async else "elevenlabs.response.duration"
        durations = [a for a in _only_span(exporter, "elevenlabs.create_speech").attributes if "duration" in a]
        assert durations == [name]


@sync_and_async
class TestCartesia:
    SPEECH = {
        "model_id": "sonic-3",
        "transcript": "hi",
        "voice": {"mode": "id", "id": "v-1"},
        "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": 8000},
    }

    @pytest.fixture(autouse=True)
    def instrumentor(self) -> Iterator[Any]:
        pytest.importorskip("cartesia")
        from netra.instrumentation.libraries.cartesia import NetraCartesiaInstrumentor

        instrumentor = NetraCartesiaInstrumentor()
        instrumentor.instrument(tracer_provider=_PROVIDER)
        yield instrumentor
        instrumentor.uninstrument()

    @pytest.fixture
    def client(self, is_async: bool, base_url: str) -> Any:
        import cartesia

        return (cartesia.AsyncCartesia if is_async else cartesia.Cartesia)(api_key="fake", base_url=base_url)

    def _run(self, is_async: bool, result: Any) -> Any:
        return asyncio.run(_await(result)) if is_async else result

    @pytest.mark.parametrize("method", ["generate", "bytes"])
    def test_speech(
        self, client: Any, method: str, is_async: bool, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The deprecated ``bytes`` calls ``generate``, and must not give a second span."""
        _set_reply(monkeypatch, Reply(audio=AUDIO, end=""))
        self._run(is_async, getattr(client.tts, method)(**self.SPEECH))

        span = _only_span(exporter, "cartesia.tts")
        assert span.status.status_code == StatusCode.OK
        assert span.attributes["gen_ai.request.model"] == "sonic-3"
        assert "output" not in span.attributes

    @pytest.mark.parametrize("method", ["generate_sse", "sse"])
    def test_event_stream(
        self, client: Any, method: str, is_async: bool, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunk = {"type": "chunk", "data": "aGk=", "done": False, "status_code": 206, "step_time": 1.0}
        _set_reply(monkeypatch, Reply(events=[chunk, chunk], end=""))

        assert len(_read(is_async, getattr(client.tts, method)(**self.SPEECH))) == 2
        assert _only_span(exporter, "cartesia.tts").status.status_code == StatusCode.OK

    def test_uninstrument(
        self, instrumentor: Any, client: Any, is_async: bool, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_reply(monkeypatch, Reply(audio=AUDIO, end=""))
        instrumentor.uninstrument()
        self._run(is_async, client.tts.generate(**self.SPEECH))

        assert exporter.get_finished_spans() == ()


def _answer_speech(websocket: Any) -> None:
    """Answer each request on a websocket like Cartesia: two pieces of audio, then ``done``."""
    for message in websocket:
        request = json.loads(message)
        if request.get("continue") or request.get("cancel"):
            continue
        if request["transcript"] == "crash":
            websocket.close(1011)
            return
        event = {"context_id": request["context_id"], "status_code": 206, "done": False}
        if request["transcript"] == "fail":
            websocket.send(json.dumps({**event, "type": "error", "error": "bad voice", "done": True}))
            continue
        for _ in range(2):
            websocket.send(json.dumps({**event, "type": "chunk", "data": "aGk=", "step_time": 1.0}))
        websocket.send(json.dumps({**event, "type": "done", "done": True}))


class TestCartesiaWebsockets:
    """Speech is billed by its characters, so all text needs a span, however it is sent.

    Text sent in many pieces, such as the tokens of an LLM reply, shares a context and one span.
    """

    SPEECH = {
        "model_id": "sonic-3",
        "voice": {"mode": "id", "id": "v-1"},
        "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 8000},
    }

    @pytest.fixture(autouse=True)
    def instrumentor(self) -> Iterator[Any]:
        pytest.importorskip("cartesia")
        from netra.instrumentation.libraries.cartesia import NetraCartesiaInstrumentor

        instrumentor = NetraCartesiaInstrumentor()
        instrumentor.instrument(tracer_provider=_PROVIDER)
        yield instrumentor
        instrumentor.uninstrument()

    @pytest.fixture
    def urls(self) -> Iterator[Dict[str, str]]:
        serve = pytest.importorskip("websockets.sync.server").serve
        with serve(_answer_speech, "127.0.0.1", 0) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            port = server.socket.getsockname()[1]
            yield {"base_url": f"http://127.0.0.1:{port}", "websocket_base_url": f"ws://127.0.0.1:{port}"}
            server.shutdown()

    @pytest.fixture
    def client(self, urls: Dict[str, str]) -> Any:
        import cartesia

        return cartesia.Cartesia(api_key="fake", **urls)

    @staticmethod
    def _requests(exporter: Any) -> List[Any]:
        spans = exporter.get_finished_spans()
        assert {span.name for span in spans} <= {"cartesia.tts.websocket"}
        return [
            (span.attributes["gen_ai.request.model"], span.attributes["gen_ai.usage.prompt.character_count"])
            for span in spans
        ]

    def test_second_request_fails(self, client: Any, exporter: Any) -> None:
        websocket = client.tts.websocket()
        assert len(list(websocket.send(transcript="one", **self.SPEECH))) == 3
        with pytest.raises(RuntimeError, match="Error generating audio"):
            list(websocket.send(transcript="fail", **self.SPEECH))
        websocket.close()

        first, second = exporter.get_finished_spans()
        assert first.status.status_code == StatusCode.OK
        assert second.status.status_code == StatusCode.ERROR
        assert _has_exception(second)

    def test_requests_on_one_websocket(self, client: Any, exporter: Any) -> None:
        websocket = client.tts.websocket()
        assert len(list(websocket.send(transcript="one", **self.SPEECH))) == 3
        assert websocket.send(transcript="three", stream=False, **self.SPEECH).audio == b"hihi"
        websocket.close()

        assert self._requests(exporter) == [("sonic-3", 3), ("sonic-3", 5)]
        assert {span.status.status_code for span in exporter.get_finished_spans()} == {StatusCode.OK}

    def test_async_websocket(self, urls: Dict[str, str], exporter: Any) -> None:
        import cartesia

        async def run() -> int:
            websocket = await cartesia.AsyncCartesia(api_key="fake", **urls).tts.websocket()
            count = 0
            for transcript in ("one", "three"):
                async for _ in await websocket.send(transcript=transcript, **self.SPEECH):
                    count += 1
            await websocket.close()
            return count

        assert asyncio.run(run()) == 6
        assert self._requests(exporter) == [("sonic-3", 3), ("sonic-3", 5)]

    def test_async_websocket_stopped_early(self, urls: Dict[str, str], exporter: Any) -> None:
        """The span ends with the reading of the audio, not with the connection, which can stay open for long."""
        import cartesia

        async def run() -> None:
            websocket = await cartesia.AsyncCartesia(api_key="fake", **urls).tts.websocket()
            audio = await websocket.send(transcript="one", **self.SPEECH)
            await anext(audio)
            await audio.aclose()
            (span,) = exporter.get_finished_spans()
            assert span.attributes["netra.entity.cancelled"] is True
            await websocket.close()

        asyncio.run(run())
        assert self._requests(exporter) == [("sonic-3", 3)]

    @pytest.fixture
    def connection(self, client: Any) -> Iterator[Any]:
        with client.tts.websocket_connect() as connection:
            yield connection

    @staticmethod
    def _spoken(span: Any) -> Any:
        """The text on a span."""
        (message,) = json.loads(span.attributes["input"])
        return message["content"]

    def _request(self, context_id: str, transcript: str, is_last: bool) -> Dict[str, Any]:
        return {**self.SPEECH, "context_id": context_id, "transcript": transcript, "continue": not is_last}

    @pytest.mark.parametrize("method", ["websocket", "websocket_connect"])
    def test_context(self, client: Any, method: str, exporter: Any) -> None:
        connection = getattr(client.tts, method)()
        opened = connection.enter() if method == "websocket_connect" else connection
        context = opened.context()
        context.send(transcript="one", **self.SPEECH)
        context.send(transcript="three", **self.SPEECH)
        context.no_more_inputs()
        assert exporter.get_finished_spans() == ()
        assert len(list(context.receive())) == 3

        assert self._requests(exporter) == [("sonic-3", 8)]
        (span,) = exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.OK
        assert self._spoken(span) == "onethree"
        assert span.attributes["gen_ai.request.voice_id"] == "v-1"
        assert float(span.attributes["gen_ai.performance.time_to_first_token"]) > 0
        opened.close()
        assert len(exporter.get_finished_spans()) == 1

    def test_context_with_many_pieces(self, connection: Any, exporter: Any) -> None:
        context = connection.context(**self.SPEECH)
        for _ in range(300):
            context.push("word ")
        context.no_more_inputs()
        list(context.receive())

        assert self._requests(exporter) == [("sonic-3", 1500)]

    @pytest.mark.parametrize("is_model", [False, True], ids=["dict", "model"])
    def test_requests_of_one_context_without_the_helper(self, connection: Any, is_model: bool, exporter: Any) -> None:
        for request in (self._request("c-1", "one", False), self._request("c-1", "three", True)):
            if is_model:
                from cartesia.types import GenerationRequest

                request = GenerationRequest(**request)
            connection.send(request)
        assert [connection.recv().type for _ in range(3)] == ["chunk", "chunk", "done"]

        assert self._requests(exporter) == [("sonic-3", 8)]
        assert exporter.get_finished_spans()[0].status.status_code == StatusCode.OK

    def test_interleaved_contexts(self, connection: Any, exporter: Any) -> None:
        with _PROVIDER.get_tracer("app").start_as_current_span("first"):
            connection.send(self._request("c-1", "one", False))
        connection.send(self._request("c-2", "fail", True))
        connection.send(self._request("c-1", "three", True))
        assert [connection.recv().type for _ in range(4)] == ["error", "chunk", "chunk", "done"]

        app, failed, spoken = exporter.get_finished_spans()
        assert [self._spoken(failed), self._spoken(spoken)] == ["fail", "onethree"]
        assert failed.status.status_code == StatusCode.ERROR
        assert _has_exception(failed)
        assert spoken.status.status_code == StatusCode.OK
        assert spoken.parent.span_id == app.context.span_id
        assert failed.parent is None

    def test_context_id_used_again(self, connection: Any, exporter: Any) -> None:
        """The second request is sent before the audio of the first was read."""
        connection.send(self._request("c-1", "one", True))
        connection.send(self._request("c-1", "three", True))
        for _ in range(6):
            connection.recv()

        assert self._requests(exporter) == [("sonic-3", 3), ("sonic-3", 5)]
        assert {span.status.status_code for span in exporter.get_finished_spans()} == {StatusCode.OK}

    @pytest.mark.parametrize("end", ["cancel", "close", "drop_context", "drop_connection"])
    def test_context_stopped_early(self, client: Any, end: str, exporter: Any) -> None:
        manager = client.tts.websocket_connect()
        connection = manager.enter()
        context = connection.context(**self.SPEECH)
        context.push("one")
        socket = connection._connection
        if end == "cancel":
            context.cancel()
        elif end == "close":
            connection.close()
        elif end == "drop_context":
            del context
        else:
            del context, connection, manager
        gc.collect()

        assert self._requests(exporter) == [("sonic-3", 3)]
        (span,) = exporter.get_finished_spans()
        assert span.attributes["netra.entity.cancelled"] is True
        assert span.status.status_code == StatusCode.UNSET
        socket.close()

    def test_dropped_context_whose_audio_is_still_read(self, connection: Any, exporter: Any) -> None:
        connection.context(**self.SPEECH).push("one", continue_=False)
        gc.collect()
        assert exporter.get_finished_spans() == ()
        for _ in range(3):
            connection.recv()

        assert exporter.get_finished_spans()[0].status.status_code == StatusCode.OK

    def test_dropped_context_does_not_end_a_later_one_with_its_id(self, connection: Any, exporter: Any) -> None:
        first = connection.context("c-1", **self.SPEECH)
        first.push("one", continue_=False)
        list(first.receive())
        second = connection.context("c-1", **self.SPEECH)
        second.push("three")
        del first
        gc.collect()

        assert self._requests(exporter) == [("sonic-3", 3)]

    def test_audio_that_ends_before_the_text(self, connection: Any, exporter: Any) -> None:
        """A pause in the text must not give the rest of it another span."""
        connection.send(self._request("c-1", "one", False))
        connection.parse_event(json.dumps({"type": "done", "context_id": "c-1", "done": True, "status_code": 200}))
        connection.send(self._request("c-1", "three", True))
        for _ in range(3):
            connection.recv()

        assert self._requests(exporter) == [("sonic-3", 8)]
        assert exporter.get_finished_spans()[0].status.status_code == StatusCode.OK

    def test_connection_lost(self, connection: Any, exporter: Any) -> None:
        from websockets.exceptions import ConnectionClosedError

        context = connection.context(**self.SPEECH)
        context.push("crash", continue_=False)
        with pytest.raises(ConnectionClosedError):
            list(context.receive())
        connection.close()

        (span,) = exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)

    def test_context_on_a_closed_connection(self, connection: Any, exporter: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        connection.close()
        with pytest.raises(ConnectionClosed):
            connection.send(self._request("c-1", "one", True))

        (span,) = exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)

    def test_context_without_content(self, connection: Any, exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        connection.send(self._request("c-1", "one", False))
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        connection.send(self._request("c-1", "secret", True))
        for _ in range(3):
            connection.recv()

        assert self._requests(exporter) == [("sonic-3", 9)]
        assert self._spoken(exporter.get_finished_spans()[0]) == "one"

    def test_long_context_keeps_text_up_to_the_attribute_limit(
        self, connection: Any, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("netra.instrumentation.libraries.cartesia.tts_contexts.get_attribute_max_len", lambda: 10)
        for transcript in ("one two ", "three ", "four"):
            connection.send(self._request("c-1", transcript, transcript == "four"))
        for _ in range(3):
            connection.recv()

        assert self._requests(exporter) == [("sonic-3", 18)]
        assert self._spoken(exporter.get_finished_spans()[0]) == "one two th"

    def test_contexts_that_never_finish_do_not_add_up(self, connection: Any, exporter: Any) -> None:
        for number in range(300):
            connection.send(self._request(f"c-{number}", "one", False))

        ended = exporter.get_finished_spans()
        assert len(ended) == 44
        assert {span.attributes["netra.entity.cancelled"] for span in ended} == {True}

    def test_async_connection(self, urls: Dict[str, str], exporter: Any) -> None:
        import cartesia

        async def run() -> int:
            async with cartesia.AsyncCartesia(api_key="fake", **urls).tts.websocket_connect() as connection:
                context = connection.context(**self.SPEECH)
                await context.push("one")
                await context.push("three")
                await context.no_more_inputs()
                return len([event async for event in context.receive()])

        assert asyncio.run(run()) == 3
        assert self._requests(exporter) == [("sonic-3", 8)]
        assert exporter.get_finished_spans()[0].status.status_code == StatusCode.OK

    @pytest.mark.parametrize("transcript", ["fail", "crash"])
    def test_async_context_fails(self, urls: Dict[str, str], transcript: str, exporter: Any) -> None:
        import cartesia

        async def run() -> None:
            async with cartesia.AsyncCartesia(api_key="fake", **urls).tts.websocket_connect() as connection:
                context = connection.context(timeout=0.5, **self.SPEECH)
                await context.push(transcript, continue_=False)
                try:
                    assert [event.type async for event in context.receive()] == ["error"]
                except asyncio.TimeoutError:
                    assert transcript == "crash"  # the library waits on although the connection is gone

        asyncio.run(run())

        (span,) = exporter.get_finished_spans()
        assert span.status.status_code == StatusCode.ERROR
        assert _has_exception(span)

    def test_async_contexts_stopped_early(self, urls: Dict[str, str], exporter: Any) -> None:
        import cartesia

        async def run() -> None:
            async with cartesia.AsyncCartesia(api_key="fake", **urls).tts.websocket_connect() as connection:
                contexts = [connection.context(**self.SPEECH) for _ in range(2)]
                for transcript in ("one", "three"):
                    await asyncio.gather(*(context.push(transcript) for context in contexts))
                await contexts[0].cancel()
                assert len(exporter.get_finished_spans()) == 1

        asyncio.run(run())

        assert self._requests(exporter) == [("sonic-3", 8), ("sonic-3", 8)]
        assert {span.attributes["netra.entity.cancelled"] for span in exporter.get_finished_spans()} == {True}

    def test_uninstrument(self, instrumentor: Any, client: Any, exporter: Any) -> None:
        instrumentor.uninstrument()
        websocket = client.tts.websocket()
        assert len(list(websocket.send(transcript="one", **self.SPEECH))) == 3
        websocket.close()

        assert exporter.get_finished_spans() == ()
