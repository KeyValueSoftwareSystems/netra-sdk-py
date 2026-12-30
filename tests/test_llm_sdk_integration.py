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
