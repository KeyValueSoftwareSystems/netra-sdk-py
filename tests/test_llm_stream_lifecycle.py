"""How the spans of LLM calls and streams start and end, with fake SDK objects.

Covers audit findings H-15 (unset request values), H-16 (LiteLLM Responses streams), H-21 (stream
spans left current) and H-22 (stream spans lost or wrongly OK). ``test_llm_sdk_integration.py``
runs the same against the real SDKs.
"""

import asyncio
import copy
import gc
import json
import time
import weakref
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import Span, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from netra.content_capture import CONTENT_OVERRIDE_CONTEXT_KEY
from netra.instrumentation.capture.stream_utils import wrap_stream_for_root_output
from netra.instrumentation.libraries import cohere as cohere_instrumentation
from netra.instrumentation.libraries import mistralai as mistral_instrumentation
from netra.instrumentation.libraries.agno import wrappers as agno_wrappers
from netra.instrumentation.libraries.cartesia import wrappers as cartesia_wrappers
from netra.instrumentation.libraries.cerebras import wrappers as cerebras_wrappers
from netra.instrumentation.libraries.deepgram import wrappers as deepgram_wrappers
from netra.instrumentation.libraries.elevenlabs import wrappers as elevenlabs_wrappers
from netra.instrumentation.libraries.google_genai import wrappers as genai_wrappers
from netra.instrumentation.libraries.groq import wrappers as groq_wrappers
from netra.instrumentation.libraries.litellm import wrappers as litellm_wrappers
from netra.instrumentation.libraries.openai import wrappers as openai_wrappers
from netra.instrumentation.llm_common import BaseLLMStream


class NotGiven:
    """Stand-in for ``openai.NOT_GIVEN``, which the SDK detects by class name."""

    def __bool__(self) -> bool:
        return False


class Omit(NotGiven):
    """Stand-in for ``openai.omit``."""


class Reasoning(BaseModel):
    """Stand-in for ``openai.types.shared.Reasoning``."""

    effort: Optional[str] = None
    summary: Optional[str] = None


class FakeStream:
    """A stream as the SDKs return it: iterator, context manager and ``close``."""

    def __init__(self, chunks: List[Any], error: Optional[BaseException] = None, tracer: Any = None) -> None:
        self._chunks = iter(chunks)
        self._error = error
        self._tracer = tracer
        self.closed = False
        self.response = "http response"

    def _next(self) -> Any:
        if self._tracer is not None:
            self._tracer.start_span("fetch").end()
        for chunk in self._chunks:
            return chunk
        if self._error is not None:
            raise self._error
        return None

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if (chunk := self._next()) is None:
            raise StopIteration
        return chunk

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True


class FakeAsyncStream(FakeStream):
    """Async version of :class:`FakeStream`."""

    __iter__ = None  # type: ignore[assignment]
    __next__ = None  # type: ignore[assignment]

    def __aiter__(self) -> "FakeAsyncStream":
        return self

    async def __anext__(self) -> Any:
        await asyncio.sleep(0)
        if (chunk := self._next()) is None:
            raise StopAsyncIteration
        return chunk

    async def __aenter__(self) -> "FakeAsyncStream":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    async def close(self) -> None:  # type: ignore[override]
        self.closed = True


class Provider(NamedTuple):
    """One instrumented method in its sync and async form."""

    name: str
    sync_wrapper: Callable[..., Any]
    async_wrapper: Callable[..., Any]
    span_name: str
    kwargs: Dict[str, Any]
    chunks: Callable[[], List[Any]]  # says "Hel", then "lo", then that the reply is complete
    async_returns_stream: bool = False  # the async method returns its stream without being awaited
    has_text: bool = True  # speech streams carry audio, which isn't recorded, and don't say when they are complete


def _chat_chunks() -> List[Dict[str, Any]]:
    return [
        {"model": "m-1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hel"}}]},
        {"model": "m-1", "choices": [{"index": 0, "delta": {"content": "lo"}}]},
        {"model": "m-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"model": "m-1", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]


def _message_item(text: str) -> Dict[str, Any]:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _final_event(*output: Any, status: str = "completed", **fields: Any) -> Dict[str, Any]:
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    response = {"status": status, "model": "m-1", "output": list(output), "usage": usage, **fields}
    return {"type": f"response.{status}", "response": response}


def _response_events() -> List[Dict[str, Any]]:
    return [
        {"type": "response.created", "response": {"status": "in_progress", "model": "m-1", "output": []}},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "Hel"},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "lo"},
        _final_event(_message_item("Hello")),
    ]


CHAT = {"model": "m-1", "messages": [{"role": "user", "content": "hi"}], "stream": True}
RESPONSE = {"model": "m-1", "input": "hi", "stream": True}

OPENAI = Provider(
    "openai", openai_wrappers.chat_wrapper, openai_wrappers.achat_wrapper, "openai.chat", CHAT, _chat_chunks
)
OPENAI_RESPONSES = Provider(
    "openai-responses",
    openai_wrappers.responses_wrapper,
    openai_wrappers.aresponses_wrapper,
    "openai.response",
    RESPONSE,
    _response_events,
)
LITELLM = Provider(
    "litellm",
    litellm_wrappers.completion_wrapper,
    litellm_wrappers.acompletion_wrapper,
    "litellm.completion",
    CHAT,
    _chat_chunks,
)
LITELLM_RESPONSES = Provider(
    "litellm-responses",
    litellm_wrappers.responses_wrapper,
    litellm_wrappers.aresponses_wrapper,
    "litellm.responses",
    RESPONSE,
    _response_events,
)
GROQ = Provider("groq", groq_wrappers.chat_wrapper, groq_wrappers.achat_wrapper, "groq.chat", CHAT, _chat_chunks)
CEREBRAS = Provider(
    "cerebras",
    cerebras_wrappers.chat_wrapper,
    cerebras_wrappers.achat_wrapper,
    "cerebras.chat.completions",
    CHAT,
    _chat_chunks,
)


def _gemini_chunks() -> List[Any]:
    def chunk(text: Optional[str], finish_reason: Optional[str] = None, usage: Any = None) -> Any:
        candidate = SimpleNamespace(content=None, finish_reason=finish_reason)
        return SimpleNamespace(text=text, function_calls=None, candidates=[candidate], usage_metadata=usage)

    usage = SimpleNamespace(prompt_token_count=3, candidates_token_count=2, total_token_count=5)
    return [chunk("Hel"), chunk("lo"), chunk(None, "STOP", usage)]


def _mistral_event(delta: Dict[str, Any], finish_reason: Optional[str] = None, usage: Any = None) -> Any:
    delta = SimpleNamespace(**{"role": None, "content": None, "tool_calls": None, **delta})
    choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(data=SimpleNamespace(id="r-1", model="m-1", usage=usage, choices=[choice]))


def _mistral_events() -> List[Any]:
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    return [
        _mistral_event({"role": "assistant", "content": "Hel"}),
        _mistral_event({"content": "lo"}),
        _mistral_event({"content": ""}, "stop", usage),
    ]


def _cohere_end(**fields: Any) -> Any:
    usage = SimpleNamespace(billed_units=SimpleNamespace(input_tokens=3.0, output_tokens=2.0))
    delta = SimpleNamespace(**{"finish_reason": "COMPLETE", "error": None, "usage": usage, **fields})
    return SimpleNamespace(type="message-end", delta=delta)


def _cohere_events() -> List[Any]:
    def text(value: str) -> Any:
        message = SimpleNamespace(content=SimpleNamespace(text=value))
        return SimpleNamespace(type="content-delta", delta=SimpleNamespace(message=message))

    return [text("Hel"), text("lo"), _cohere_end()]


def _wrap_method(module: Any, object_name: str, method: str) -> Callable[..., Any]:
    """Return a factory of the wrapper that an instrumentation puts on ``object_name.method``."""
    (entry,) = [e for e in module.WRAPPED_METHODS if (e["object"], e["method"]) == (object_name, method)]
    factory = module._awrap if entry.get("is_async") else module._wrap
    return lambda tracer: factory(tracer, entry)


GEMINI = Provider(
    "google-genai",
    genai_wrappers.content_stream_wrapper,
    genai_wrappers.acontent_stream_wrapper,
    "genai.generate_content_stream",
    {"model": "m-1", "contents": "hi"},
    _gemini_chunks,
)
MISTRAL = Provider(
    "mistral",
    _wrap_method(mistral_instrumentation, "Chat", "stream"),
    _wrap_method(mistral_instrumentation, "Chat", "stream_async"),
    "mistralai.chat.stream",
    {"model": "m-1", "messages": CHAT["messages"]},
    _mistral_events,
)
COHERE = Provider(
    "cohere",
    _wrap_method(cohere_instrumentation, "ClientV2", "chat_stream"),
    _wrap_method(cohere_instrumentation, "AsyncClientV2", "chat_stream"),
    "cohere.chat_stream",
    {"model": "m-1", "messages": CHAT["messages"]},
    _cohere_events,
    async_returns_stream=True,
)


def _audio_chunks() -> List[Any]:
    return [b"audio 1", b"audio 2", b"audio 3"]


def _speech(name: str, sync_wrapper: Any, async_wrapper: Any, span_name: str, is_awaited: bool = False) -> Provider:
    kwargs = {"text": "hi"}
    return Provider(name, sync_wrapper, async_wrapper, span_name, kwargs, _audio_chunks, not is_awaited, False)


ELEVENLABS = _speech(
    "elevenlabs",
    elevenlabs_wrappers.create_speech_stream_wrapper,
    elevenlabs_wrappers.create_speech_stream_async_wrapper,
    "elevenlabs.create_speech_stream",
)
ELEVENLABS_CONVERT = _speech(
    "elevenlabs-convert",
    elevenlabs_wrappers.create_speech_wrapper,
    elevenlabs_wrappers.create_speech_async_wrapper,
    "elevenlabs.create_speech",
)
DEEPGRAM = _speech(
    "deepgram",
    lambda tracer: deepgram_wrappers.wrap_sync(tracer, "deepgram.generate"),
    deepgram_wrappers.wrap_async_generator,
    "deepgram.generate",
)
CARTESIA = _speech(
    "cartesia",
    cartesia_wrappers.tts_bytes_wrapper,
    cartesia_wrappers.async_tts_wrapper,
    "cartesia.tts",
    is_awaited=True,
)


def _agno_events() -> List[Any]:
    done = SimpleNamespace(event="RunCompleted", content="Hello", metrics={"input_tokens": 3, "output_tokens": 2})
    return [SimpleNamespace(event="RunContent", content=text) for text in ("Hel", "lo")] + [done]


def _agno_chunks() -> List[Any]:
    return [SimpleNamespace(event="AssistantResponse", content=t, tool_calls=None) for t in ("Hel", "lo", None)]


AGNO = Provider(
    "agno",
    agno_wrappers.agent_run_wrapper,
    agno_wrappers.agent_arun_wrapper,
    "agno.agent.run.unknown",
    {"stream": True},
    _agno_events,
    True,
)
TEXT_PROVIDERS = [OPENAI, OPENAI_RESPONSES, LITELLM, LITELLM_RESPONSES, GROQ, CEREBRAS, GEMINI, MISTRAL, COHERE, AGNO]
PROVIDERS = [*TEXT_PROVIDERS, ELEVENLABS, ELEVENLABS_CONVERT, DEEPGRAM, CARTESIA]
INSTRUMENTATION_MODULES = [
    openai_wrappers,
    litellm_wrappers,
    groq_wrappers,
    cerebras_wrappers,
    genai_wrappers,
    mistral_instrumentation,
    cohere_instrumentation,
    elevenlabs_wrappers,
    deepgram_wrappers,
    cartesia_wrappers,
    agno_wrappers,
]

every_provider = pytest.mark.parametrize("provider", PROVIDERS, ids=lambda provider: provider.name)
every_text_provider = pytest.mark.parametrize("provider", TEXT_PROVIDERS, ids=lambda provider: provider.name)
sync_and_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


class Reader:
    """Drives a sync or an async stream with the same test code."""

    def __init__(self, tracer: Any, provider: Provider, is_async: bool) -> None:
        self._tracer = tracer
        self._provider = provider
        self._is_async = is_async
        self._loop = asyncio.new_event_loop() if is_async else None

    def _run(self, result: Any) -> Any:
        return self._loop.run_until_complete(result) if self._loop is not None else result

    def open(self, chunks: List[Any], error: Optional[BaseException] = None, tracer: Any = None) -> Any:
        """Make the call and return ``(wrapped stream, provider's stream)``."""
        inner = (FakeAsyncStream if self._is_async else FakeStream)(chunks, error, tracer)
        return self.call(inner), inner

    def call(self, response: Any, **kwargs: Any) -> Any:
        """Call the instrumented method with a provider that returns, or raises, ``response``."""

        def answer(*args: Any, **kwargs: Any) -> Any:
            if isinstance(response, BaseException):
                raise response
            return response

        async def answer_async(*args: Any, **kwargs: Any) -> Any:
            return answer()

        kwargs = {**self._provider.kwargs, **kwargs}
        if self._is_async and self._provider.async_returns_stream:
            is_awaited = self._provider is AGNO and not kwargs["stream"]
            result = self._provider.async_wrapper(self._tracer)(
                answer_async if is_awaited else answer, None, (), kwargs
            )
            return self._run(result) if is_awaited else result
        if self._is_async:
            return self._run(self._provider.async_wrapper(self._tracer)(answer_async, None, (), kwargs))
        return self._provider.sync_wrapper(self._tracer)(answer, None, (), kwargs)

    def next(self, stream: Any) -> Any:
        return self._run(anext(stream)) if self._is_async else next(stream)

    def read(self, stream: Any, limit: Optional[int] = None) -> List[Any]:
        """Read ``limit`` chunks, or all of them."""
        chunks: List[Any] = []
        while limit is None or len(chunks) < limit:
            try:
                chunks.append(self.next(stream))
            except (StopIteration, StopAsyncIteration):
                break
        return chunks

    def close(self, stream: Any) -> None:
        self._run(stream.close())

    def read_in_with_block(self, stream: Any, limit: int, error: Optional[BaseException] = None) -> None:
        def body(entered: Any) -> None:
            assert entered is stream

        async def run() -> None:
            async with stream as entered:
                body(entered)
                for _ in range(limit):
                    await anext(entered)
                if error is not None:
                    raise error

        if self._is_async:
            self._run(run())
            return
        with stream as entered:
            body(entered)
            for _ in range(limit):
                next(entered)
            if error is not None:
                raise error


@pytest.fixture
def reader(tracer: Any, provider: Provider, is_async: bool) -> Reader:
    return Reader(tracer, provider, is_async)


def _is_of(span: Any, provider: Provider) -> bool:
    """Cohere and Mistral name the spans of their async methods differently."""
    return str(span.name).replace(".async.", ".").removesuffix("_async") == provider.span_name


def _only_span(exporter: InMemorySpanExporter, provider: Provider) -> Any:
    spans = [span for span in exporter.get_finished_spans() if _is_of(span, provider)]
    assert len(spans) == 1
    return spans[0]


def _exceptions(span: Any) -> List[Any]:
    return [dict(event.attributes) for event in span.events if event.name == "exception"]


def _assert_ok(span: Any) -> None:
    assert span.status.status_code == StatusCode.OK
    assert "netra.entity.cancelled" not in span.attributes
    assert _exceptions(span) == []


def _assert_failed(span: Any, message: str) -> None:
    assert span.status.status_code == StatusCode.ERROR
    assert message in span.status.description
    assert [event["exception.message"] for event in _exceptions(span)] == [message]


def _assert_cancelled(span: Any) -> None:
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True
    assert _exceptions(span) == []


def _output_text(span: Any) -> str:
    output = span.attributes.get("output", "[]")
    if not output.startswith("["):  # Agno records the text of a run as it is
        return str(output)
    return "".join(entry["content"] for entry in json.loads(output))


def _assert_text(span: Any, provider: Provider, *expected: str) -> None:
    if provider.has_text:
        assert _output_text(span) in expected
    else:
        assert "output" not in span.attributes


@every_text_provider
@sync_and_async
def test_closed_after_the_reply_is_complete(reader: Reader, provider: Provider, exporter: Any) -> None:
    stream, inner = reader.open(provider.chunks())
    reader.read(stream, limit=4 if provider.kwargs is RESPONSE else 3)
    reader.close(stream)

    _assert_ok(_only_span(exporter, provider))
    assert inner.closed


@every_provider
@sync_and_async
class TestOutcome:
    """Each way a stream can end gives one span with the right outcome and what was received."""

    def test_read_to_the_end(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks())

        assert reader.read(stream) == provider.chunks()

        span = _only_span(exporter, provider)
        _assert_ok(span)
        _assert_text(span, provider, "Hello")
        # Agno's tokens are on the spans of the model provider.
        expected_tokens = 3 if provider.has_text and provider is not AGNO else None
        assert span.attributes.get("gen_ai.usage.prompt_tokens") == expected_tokens
        assert stream._netra_output == ("Hello" if provider.has_text else "")

    def test_closed_early(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, inner = reader.open(provider.chunks())
        reader.read(stream, limit=2)
        assert exporter.get_finished_spans() == ()
        reader.close(stream)
        reader.close(stream)

        span = _only_span(exporter, provider)
        _assert_cancelled(span)
        _assert_text(span, provider, "Hel", "Hello")  # the first Responses API event has no text
        assert inner.closed

    def test_dropped_early(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks())
        reader.read(stream, limit=1)
        del stream
        gc.collect()

        _assert_cancelled(_only_span(exporter, provider))

    def test_never_read(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks())
        del stream
        gc.collect()

        _assert_cancelled(_only_span(exporter, provider))

    def test_provider_fails_midway(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks()[:2], error=ConnectionError("dropped"))

        with pytest.raises(ConnectionError, match="dropped"):
            reader.read(stream)

        span = _only_span(exporter, provider)
        _assert_failed(span, "dropped")
        _assert_text(span, provider, "Hel", "Hello")

    def test_provider_fails_before_the_stream_starts(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        with pytest.raises(RuntimeError, match="rate limited"):
            reader.call(RuntimeError("rate limited"))

        _assert_failed(_only_span(exporter, provider), "rate limited")

    def test_cancelled_midway(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks()[:2], error=asyncio.CancelledError())

        with pytest.raises(asyncio.CancelledError):
            reader.read(stream)

        _assert_cancelled(_only_span(exporter, provider))

    def test_cancelled_before_the_stream_starts(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        with pytest.raises(asyncio.CancelledError):
            reader.call(asyncio.CancelledError())

        _assert_cancelled(_only_span(exporter, provider))

    def test_with_block_left_early(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, inner = reader.open(provider.chunks())
        reader.read_in_with_block(stream, limit=1)

        _assert_cancelled(_only_span(exporter, provider))
        assert inner.closed

    def test_app_raises_in_with_block(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, inner = reader.open(provider.chunks())

        with pytest.raises(ValueError, match="app bug"):
            reader.read_in_with_block(stream, limit=1, error=ValueError("app bug"))

        _assert_failed(_only_span(exporter, provider), "app bug")
        assert inner.closed

    def test_root_output_wrapper_stopped_early(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks())
        committed: List[Any] = []
        outer = wrap_stream_for_root_output(stream, committed.append)
        reader.read(outer, limit=2)
        del stream, outer
        gc.collect()

        _assert_cancelled(_only_span(exporter, provider))
        assert committed in ((["Hel"], ["Hello"]) if provider.has_text else ([""],))


def _malformed_chunks() -> List[Any]:
    return [
        {"choices": "nope"},
        {"choices": [None, {"index": "x"}, {"index": 10**9, "delta": {"content": "huge"}}]},
        {"choices": [{"index": -1, "delta": {"content": "negative"}}, {"delta": {"tool_calls": 7}}]},
        {"output_index": 0, "type": "response.output_text.delta", "delta": {"not": "text"}},
        {"response": "nope", "usage": "nope"},
        object(),
    ]


@every_provider
@sync_and_async
class TestTransparency:
    """The application sees the provider's stream, whatever happens to the telemetry."""

    def test_malformed_chunks_reach_the_app(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        malformed = _malformed_chunks()
        stream, _ = reader.open(malformed)

        assert reader.read(stream) == malformed
        _assert_ok(_only_span(exporter, provider))

    def test_failing_telemetry_reaches_no_one(
        self, reader: Reader, provider: Provider, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise TypeError("telemetry bug")

        for module in INSTRUMENTATION_MODULES:
            for name in ("model_as_dict", "set_request_attributes", "set_response_attributes", "build_messages"):
                monkeypatch.setattr(module, name, fail, raising=False)
        stream, _ = reader.open(provider.chunks())
        assert reader.read(stream) == provider.chunks()
        assert reader.call({"choices": []}, stream=False) == {"choices": []}

        assert [span.status.status_code for span in exporter.get_finished_spans()] == [StatusCode.OK] * 2

    def test_status_that_cannot_be_set_reaches_no_one(
        self, reader: Reader, provider: Provider, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("telemetry failed")

        monkeypatch.setattr(Span, "set_status", fail)
        stream, _ = reader.open(provider.chunks())

        assert reader.read(stream) == provider.chunks()
        assert reader.call("not a stream") == "not a stream"
        assert len([span for span in exporter.get_finished_spans() if _is_of(span, provider)]) == 2

    def test_stream_that_cannot_be_wrapped(
        self, reader: Reader, provider: Provider, exporter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("telemetry failed")

        monkeypatch.setattr(BaseLLMStream, "__init__", fail)
        stream, response = reader.open(provider.chunks())

        assert stream is response
        assert _only_span(exporter, provider).status.status_code == StatusCode.OK

    def test_copy(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open(provider.chunks())

        assert reader.read(copy.copy(stream)) == provider.chunks()
        assert _only_span(exporter, provider).status.status_code == StatusCode.OK

    def test_app_sets_attributes(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        """Also on a generator, which takes no attributes itself."""

        async def agenerate() -> Any:
            yield None

        response = agenerate() if reader._is_async else iter(())
        stream = reader.call(response)
        stream.request_id = "r-1"

        assert stream.request_id == "r-1"
        assert not hasattr(stream, "missing")

        del stream.request_id
        assert not hasattr(stream, "request_id")
        with pytest.raises(AttributeError):
            del stream.request_id

    def test_stream_object_keeps_its_type_and_attributes(self, reader: Reader, provider: Provider) -> None:
        stream, inner = reader.open(provider.chunks())

        assert isinstance(stream, type(inner))
        assert stream.response == "http response"

    def test_response_that_is_not_a_stream(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        """``with_raw_response`` returns the HTTP response of a streaming call."""
        raw = SimpleNamespace(headers={})

        assert reader.call(raw) is raw
        _assert_ok(_only_span(exporter, provider))


@pytest.mark.parametrize("provider", [OPENAI, GROQ, CEREBRAS], ids=lambda provider: provider.name)
@sync_and_async
def test_first_token_of_a_raw_response_is_not_recorded(reader: Reader, provider: Provider, exporter: Any) -> None:
    """Netra sees the headers only: the application reads the tokens itself."""
    reader.call(SimpleNamespace(headers={}))

    assert [name for name in _only_span(exporter, provider).attributes if "first_token" in name] == []


@pytest.mark.parametrize("provider", [OPENAI], ids=lambda provider: provider.name)
@pytest.mark.parametrize("code,status", [(0, StatusCode.UNSET), (1, StatusCode.ERROR)])
@sync_and_async
def test_app_exits_while_reading(
    reader: Reader, provider: Provider, exporter: Any, code: int, status: StatusCode
) -> None:
    stream, _ = reader.open(provider.chunks())
    with pytest.raises(SystemExit):
        reader.read_in_with_block(stream, limit=1, error=SystemExit(code))

    assert _only_span(exporter, provider).status.status_code == status


@every_provider
@sync_and_async
class TestCurrentSpan:
    def test_span_is_current_only_while_a_chunk_is_fetched(
        self, reader: Reader, provider: Provider, exporter: Any, tracer: Any
    ) -> None:
        with tracer.start_as_current_span("app") as app:
            stream, _ = reader.open(provider.chunks(), tracer=tracer)
            reader.read(stream, limit=1)
            assert trace.get_current_span() is app
            tracer.start_span("between").end()
            reader.read(stream)
        spans = {span.name: span for span in exporter.get_finished_spans()}

        assert spans["between"].parent.span_id == app.get_span_context().span_id
        assert spans["fetch"].parent.span_id == _only_span(exporter, provider).context.span_id


@every_provider
@sync_and_async
def test_content_off(reader: Reader, provider: Provider, exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    stream, _ = reader.open(provider.chunks())
    reader.read(stream)
    stream, _ = reader.open(provider.chunks())
    reader.read(stream, limit=2)
    reader.close(stream)
    stream, _ = reader.open(provider.chunks()[:2], error=ConnectionError("dropped"))
    with pytest.raises(ConnectionError):
        reader.read(stream)

    spans = [span for span in exporter.get_finished_spans() if _is_of(span, provider)]
    assert len(spans) == 3
    for span in spans:
        recorded = str([dict(span.attributes), [dict(event.attributes) for event in span.events]])
        for content in ("Hel", "'hi'", '"hi"'):
            assert content not in recorded


@every_text_provider
@sync_and_async
def test_reply_is_recorded_under_the_content_override_of_the_call(
    reader: Reader, provider: Provider, exporter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting of the call applies to its reply, also when garbage collection ends the span."""
    from opentelemetry import context as otel_context

    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
    token = otel_context.attach(otel_context.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True))
    stream, _ = reader.open(provider.chunks())
    otel_context.detach(token)
    reader.read(stream, limit=2)
    del stream
    gc.collect()

    assert _output_text(_only_span(exporter, provider)) in ("Hel", "Hello")


TWO_TOOL_CALLS = [
    {"model": "m-1", "choices": [{"index": 0, "delta": {"content": "Checking."}}]},
    {
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "get", "arguments": ""}}]},
            }
        ]
    },
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a": 1}'}}]}}]},
    {
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 1, "id": "call_b", "function": {"name": "put", "arguments": "{}"}}]},
            }
        ]
    },
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
]


@pytest.mark.parametrize("provider", [OPENAI, LITELLM, GROQ, CEREBRAS], ids=lambda provider: provider.name)
@sync_and_async
def test_text_and_two_tool_calls_are_recorded(reader: Reader, provider: Provider, exporter: Any) -> None:
    stream, _ = reader.open(TWO_TOOL_CALLS)
    reader.read(stream)

    span = _only_span(exporter, provider)
    assert json.loads(span.attributes["output"]) == [
        {"role": "assistant", "content": "Checking."},
        {
            "role": "assistant",
            "content": json.dumps({"name": "get", "arguments": '{"a": 1}'}),
            "tool_call_id": "call_a",
        },
        {
            "role": "assistant",
            "content": json.dumps({"name": "put", "arguments": "{}"}),
            "tool_call_id": "call_b",
            "finish_reason": "tool_calls",
        },
    ]
    assert span.attributes["gen_ai.response.finish_reason"] == "tool_calls"


@pytest.mark.parametrize("provider", [COHERE], ids=lambda provider: provider.name)
@pytest.mark.parametrize(
    "fields,message",
    [({"finish_reason": "ERROR"}, "ERROR"), ({"finish_reason": None, "error": "overloaded"}, "overloaded")],
    ids=["finish-reason", "error-text"],
)
@sync_and_async
def test_cohere_reports_a_failure_in_its_last_event(
    reader: Reader, provider: Provider, exporter: Any, fields: Dict[str, Any], message: str
) -> None:
    events = [*_cohere_events()[:2], _cohere_end(**fields)]
    stream, _ = reader.open(events)

    assert reader.read(stream) == events
    span = _only_span(exporter, provider)
    _assert_failed(span, message)
    assert _output_text(span) == "Hello"


@pytest.mark.parametrize("provider", [MISTRAL, COHERE], ids=lambda provider: provider.name)
@sync_and_async
def test_chunks_leave_no_events_on_the_span(reader: Reader, provider: Provider, exporter: Any) -> None:
    """The events had no content, and a span keeps only its last 128."""
    stream, _ = reader.open(provider.chunks())
    reader.read(stream)

    assert _only_span(exporter, provider).events == ()


@pytest.mark.parametrize("provider", [GEMINI], ids=lambda provider: provider.name)
@pytest.mark.parametrize("reason", ["CONTINUATION", "FINISH_REASON_UNSPECIFIED"])
@sync_and_async
def test_gemini_reply_with_more_to_come_is_not_complete(
    reader: Reader, provider: Provider, exporter: Any, reason: str
) -> None:
    chunk, *rest = _gemini_chunks()
    chunk.candidates[0].finish_reason = reason
    stream, _ = reader.open([chunk, *rest])
    reader.read(stream, limit=1)
    reader.close(stream)

    _assert_cancelled(_only_span(exporter, provider))


FUNCTION_CALL = {"type": "function_call", "name": "get", "arguments": '{"a": 1}', "call_id": "call_a"}
REASONING = {"type": "reasoning", "content": None, "summary": [{"type": "summary_text", "text": "thinking"}]}
RESPONSES_PROVIDERS = pytest.mark.parametrize(
    "provider", [OPENAI_RESPONSES, LITELLM_RESPONSES], ids=lambda provider: provider.name
)
RECORDED_CALL = {
    "role": "assistant",
    "content": json.dumps({"name": "get", "arguments": '{"a": 1}'}),
    "tool_call_id": "call_a",
}


@RESPONSES_PROVIDERS
@sync_and_async
class TestResponsesApi:
    def test_reasoning_item_and_tool_call(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open([_final_event(REASONING, FUNCTION_CALL)])
        reader.read(stream)

        span = _only_span(exporter, provider)
        _assert_ok(span)
        assert json.loads(span.attributes["output"]) == [RECORDED_CALL]

    def test_tool_call_of_a_stream_that_stops_early(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        added = {**FUNCTION_CALL, "arguments": ""}
        events = [
            {"type": "response.output_item.added", "output_index": 1, "item": added},
            {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": '{"a": '},
            {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "1}"},
        ]
        stream, _ = reader.open(events)
        reader.read(stream, limit=3)
        reader.close(stream)

        span = _only_span(exporter, provider)
        _assert_cancelled(span)
        assert json.loads(span.attributes["output"]) == [RECORDED_CALL]

    def test_text_of_a_finished_item_is_recorded_once(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        *events, _ = _response_events()
        events.append({"type": "response.output_item.done", "output_index": 0, "item": _message_item("Hello")})
        stream, _ = reader.open(events)
        reader.read(stream, limit=len(events))
        reader.close(stream)

        assert _output_text(_only_span(exporter, provider)) == "Hello"

    def test_pieces_of_a_complete_reply_are_not_kept(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        """The last event has the whole reply, and the application may keep the stream object."""
        stream, _ = reader.open(_response_events())
        reader.read(stream)

        assert (stream._self_response_items, stream._self_response_deltas) == ({}, {})
        assert _output_text(_only_span(exporter, provider)) == "Hello"

    def test_generated_image_is_not_kept(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        class Image(str):
            """A string that a weak reference can point to."""

        image = Image("aGk=")
        item = {"type": "image_generation_call", "result": image}
        reference = weakref.ref(image)
        stream, response = reader.open([{"type": "response.output_item.done", "output_index": 0, "item": item}])
        reader.next(stream)
        del image, item
        response._chunks = iter(())
        gc.collect()

        assert reference() is None

    def test_long_reply_is_read_in_linear_time(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        """Joining the text again for each piece took over ten seconds here, instead of a fraction of one."""
        delta = {"type": "response.output_text.delta", "output_index": 0, "delta": "x" * 4000}
        stream, _ = reader.open([delta] * 12000)
        start = time.process_time()
        reader.read(stream, limit=12000)

        assert time.process_time() - start < 5

    def test_failed_response(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        error = {"code": "server_error", "message": "overloaded"}
        events = [*_response_events()[:3], _final_event(status="failed", error=error)]
        stream, _ = reader.open(events)

        assert reader.read(stream) == events
        span = _only_span(exporter, provider)
        _assert_failed(span, "server_error: overloaded")
        assert _output_text(span) == "Hello"
        assert span.attributes["gen_ai.usage.prompt_tokens"] == 3

    def test_error_event(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        stream, _ = reader.open([{"type": "error", "code": "rate_limit", "message": "slow down", "param": None}])
        reader.read(stream)

        _assert_failed(_only_span(exporter, provider), "rate_limit: slow down")

    def test_error_event_of_a_cancelled_stream(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        """What the provider reported explains the end better than the cancellation that followed."""
        event = {"type": "error", "code": "rate_limit", "message": "slow down", "param": None}
        stream, _ = reader.open([event], asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            reader.read(stream)

        _assert_failed(_only_span(exporter, provider), "rate_limit: slow down")

    def test_time_to_first_token(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        created, delta, *_ = _response_events()
        for events, is_recorded in (([created], False), ([created, delta], True)):
            exporter.clear()
            stream, _ = reader.open(events)
            reader.read(stream)
            attributes = _only_span(exporter, provider).attributes
            assert ("gen_ai.performance.time_to_first_token" in attributes) is is_recorded

    def test_incomplete_response(self, reader: Reader, provider: Provider, exporter: Any) -> None:
        details = {"reason": "max_output_tokens"}
        stream, _ = reader.open([_final_event(_message_item("Hel"), status="incomplete", incomplete_details=details)])
        reader.read(stream)

        span = _only_span(exporter, provider)
        _assert_ok(span)
        assert _output_text(span) == "Hel"
        assert span.attributes["gen_ai.response.finish_reason"] == "max_output_tokens"

    @pytest.mark.parametrize("streaming", [False, True], ids=["non-stream", "stream"])
    @pytest.mark.parametrize(
        "reasoning,recorded",
        [
            pytest.param(NotGiven(), None, id="NOT_GIVEN"),
            pytest.param(Omit(), None, id="omit"),
            pytest.param(Reasoning(effort="low"), {"effort": "low"}, id="object"),
            pytest.param({"effort": "low", "summary": Omit()}, {"effort": "low"}, id="dict"),
        ],
    )
    def test_unset_and_object_parameters(
        self, reader: Reader, provider: Provider, exporter: Any, reasoning: Any, recorded: Any, streaming: bool
    ) -> None:
        response = _final_event(_message_item("ok"))["response"]
        kwargs = {"reasoning": reasoning, "temperature": NotGiven(), "max_output_tokens": Omit(), "stream": streaming}

        assert reader.call(response, **kwargs) is response

        attributes = _only_span(exporter, provider).attributes
        assert json.loads(attributes.get("llm.request.reasoning_effort", "null")) == recorded
        assert "gen_ai.request.temperature" not in attributes
        assert "gen_ai.request.max_tokens" not in attributes


@every_provider
@sync_and_async
def test_failing_call_without_stream(reader: Reader, provider: Provider, exporter: Any) -> None:
    """Groq replaced the provider's exception with its own ``UnboundLocalError``."""
    with pytest.raises(RuntimeError, match="rate limited"):
        reader.call(RuntimeError("rate limited"), stream=False)

    _assert_failed(_only_span(exporter, provider), "rate limited")
