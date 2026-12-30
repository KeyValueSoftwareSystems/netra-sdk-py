"""How the spans of Deepgram and Cartesia websocket connections end, with fake connections."""

import asyncio
import gc
from typing import Any, Callable, Dict, Iterator, List, Optional

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries.cartesia.wrappers import tts_ws_wrapper
from netra.instrumentation.libraries.deepgram.wrappers import wrap_connect, wrap_connect_async


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


def _span(exporter: InMemorySpanExporter) -> Any:
    (span,) = exporter.get_finished_spans()
    return span


def _exception_messages(span: Any) -> List[Any]:
    return [event.attributes["exception.message"] for event in span.events if event.name == "exception"]


class Connection:
    """A Deepgram connection, which calls the handlers that the application registered."""

    def __init__(self) -> None:
        self.handlers: Dict[str, Callable[[Any], None]] = {}

    def on(self, event: str, handler: Callable[[Any], None]) -> None:
        self.handlers[event] = handler


class Connect:
    """What Deepgram's ``connect()`` returns, for both ``with`` and ``async with``."""

    def __init__(self, connect_error: Optional[Exception] = None, close_error: Optional[Exception] = None) -> None:
        self.connect_error = connect_error
        self.close_error = close_error

    def __enter__(self) -> Connection:
        if self.connect_error is not None:
            raise self.connect_error
        return Connection()

    def __exit__(self, *exc: Any) -> None:
        if self.close_error is not None:
            raise self.close_error

    async def __aenter__(self) -> Connection:
        return self.__enter__()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
class TestDeepgram:
    def _connect(self, tracer: Any, is_async: bool, connect: Connect) -> Any:
        wrapper = (wrap_connect_async if is_async else wrap_connect)(tracer, "deepgram.listen.v1.connect")
        return wrapper(lambda **kwargs: connect, None, (), {"model": "nova-3"})

    def _use(self, tracer: Any, is_async: bool, connect: Connect, body: Callable[[Any], None]) -> None:
        async def run() -> None:
            async with self._connect(tracer, is_async, connect) as connection:
                body(connection)

        if is_async:
            asyncio.run(run())
            return
        with self._connect(tracer, is_async, connect) as connection:
            body(connection)

    def test_closed_normally(self, tracer: Any, exporter: Any, is_async: bool) -> None:
        self._use(tracer, is_async, Connect(), lambda connection: None)

        assert _span(exporter).status.status_code == StatusCode.OK
        assert _span(exporter).attributes["gen_ai.request.model"] == "nova-3"

    def test_connecting_fails(self, tracer: Any, exporter: Any, is_async: bool) -> None:
        with pytest.raises(ConnectionError, match="refused"):
            self._use(tracer, is_async, Connect(connect_error=ConnectionError("refused")), lambda connection: None)

        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["refused"]

    def test_closing_fails(self, tracer: Any, exporter: Any, is_async: bool) -> None:
        with pytest.raises(ConnectionError, match="lost"):
            self._use(tracer, is_async, Connect(close_error=ConnectionError("lost")), lambda connection: None)

        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["lost"]

    def test_app_raises(self, tracer: Any, exporter: Any, is_async: bool) -> None:
        def body(connection: Any) -> None:
            raise ValueError("app bug")

        with pytest.raises(ValueError, match="app bug"):
            self._use(tracer, is_async, Connect(), body)

        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["app bug"]

    @pytest.mark.parametrize("error", [ConnectionError("lost"), "lost"], ids=["exception", "text"])
    def test_error_event_reaches_the_app(self, tracer: Any, exporter: Any, is_async: bool, error: Any) -> None:
        received: List[Any] = []

        def body(connection: Any) -> None:
            connection.on("ERROR", received.append)
            connection.handlers["ERROR"](error)

        self._use(tracer, is_async, Connect(), body)

        assert received == [error]
        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["lost"]

    def test_never_entered(self, tracer: Any, exporter: Any, is_async: bool) -> None:
        self._connect(tracer, is_async, Connect())
        gc.collect()

        assert _span(exporter).status.status_code == StatusCode.UNSET
        assert _span(exporter).attributes["netra.entity.cancelled"] is True


class TtsWebsocket:
    """A Cartesia connection."""

    def __init__(self, error: Optional[Exception] = None) -> None:
        self.error = error
        self.is_closed = False

    def connect(self) -> str:
        return "connected"

    def send(self, stream: bool = True, **kwargs: Any) -> Any:
        return self._chunks() if stream else b"all audio"

    def _chunks(self) -> Iterator[bytes]:
        yield b"audio 1"
        if self.error is not None:
            raise self.error
        yield b"audio 2"

    def close(self) -> None:
        self.is_closed = True


class TestCartesiaTts:
    """Cartesia 2.x. ``test_llm_sdk_integration.py`` has the newer releases."""

    def _open(self, tracer: Any, websocket: TtsWebsocket) -> Any:
        return tts_ws_wrapper(tracer)(lambda **kwargs: websocket, None, (), {})

    def test_each_request_has_its_own_span(self, tracer: Any, exporter: Any) -> None:
        websocket = TtsWebsocket()
        with self._open(tracer, websocket) as opened:
            assert opened.connect() == "connected"
            for transcript in ("hi", "there"):
                assert list(opened.send(model_id="sonic-3", transcript=transcript)) == [b"audio 1", b"audio 2"]

        assert websocket.is_closed
        spans = exporter.get_finished_spans()
        assert [span.attributes["gen_ai.usage.prompt.character_count"] for span in spans] == [2, 5]
        assert {span.attributes["gen_ai.request.model"] for span in spans} == {"sonic-3"}
        assert {span.status.status_code for span in spans} == {StatusCode.OK}

    def test_whole_audio(self, tracer: Any, exporter: Any) -> None:
        """``stream=False`` returned a generator instead of the audio."""
        assert self._open(tracer, TtsWebsocket()).send(stream=False) == b"all audio"

        assert len(exporter.get_finished_spans()) == 1

    def test_opening_fails(self, tracer: Any, exporter: Any) -> None:
        def fail(**kwargs: Any) -> None:
            raise ConnectionError("refused")

        with pytest.raises(ConnectionError, match="refused"):
            tts_ws_wrapper(tracer)(fail, None, (), {})

        assert _exception_messages(_span(exporter)) == ["refused"]

    def test_provider_fails(self, tracer: Any, exporter: Any) -> None:
        opened = self._open(tracer, TtsWebsocket(ConnectionError("lost")))
        with pytest.raises(ConnectionError, match="lost"):
            list(opened.send(transcript="hi"))

        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["lost"]

    def test_app_raises_while_reading(self, tracer: Any, exporter: Any) -> None:
        with pytest.raises(ValueError, match="app failed"):
            with self._open(tracer, TtsWebsocket()) as opened:
                for _ in opened.send(transcript="hi"):
                    raise ValueError("app failed")

        assert _span(exporter).status.status_code == StatusCode.ERROR
        assert _exception_messages(_span(exporter)) == ["app failed"]

    def test_second_request_after_one_stopped_early(self, tracer: Any, exporter: Any) -> None:
        with self._open(tracer, TtsWebsocket()) as opened:
            next(opened.send(transcript="hi"))
            assert len(list(opened.send(transcript="there"))) == 2

        cancelled, complete = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time)
        assert cancelled.attributes["netra.entity.cancelled"] is True
        assert complete.status.status_code == StatusCode.OK

    def test_stopped_early(self, tracer: Any, exporter: Any) -> None:
        opened = self._open(tracer, TtsWebsocket())
        for _ in opened.send(transcript="hi"):
            break
        gc.collect()

        assert _span(exporter).attributes["netra.entity.cancelled"] is True
