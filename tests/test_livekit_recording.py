"""Tests for the LiveKit call recording: reuse vs own recorder, the upload request, and failure handling."""

import asyncio
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import httpx
import pytest

from netra.config import Config
from netra.instrumentation.libraries.livekit import recording
from netra.netra_logger import NOTICE_LOGGER_NAME

_URL = "https://ingest.example/telemetry/v1/audio/recording"
_TRACE_ID = 0xABC
_SESSION_START_MS = 1_700_000_000_000


class _FakeRecorder:
    """Stands in for RecorderIO: a file, a start clock and an aclose."""

    def __init__(self, path: Optional[Path], *, recording: bool = True, started_at: Optional[float] = None) -> None:
        self.output_path = path
        self.recording = recording
        self.recording_started_at = started_at if started_at is not None else _SESSION_START_MS / 1000 + 0.25
        self.closed = 0
        self.fail_close = False

    async def aclose(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("encoder died")


def _config() -> Any:
    return SimpleNamespace(audio_endpoint=lambda: _URL, audio_api_key="key-1")


def _session(recorder: Optional[_FakeRecorder] = None) -> Any:
    return SimpleNamespace(_recorder_io=recorder)


class _Server:
    """Records requests and answers them from a list of statuses."""

    def __init__(self, statuses: List[int], delay: float = 0.0) -> None:
        self.statuses = statuses
        self.delay = delay
        self.requests: List[httpx.Request] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        status = self.statuses[min(len(self.requests), len(self.statuses)) - 1]
        return httpx.Response(status)


class _FakeJob:
    """Stands in for LiveKit's JobContext: a session directory."""

    def __init__(self, session_directory: Optional[Path] = None) -> None:
        self.session_directory = session_directory


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _FakeJob:
    job = _FakeJob(tmp_path / "job-session")
    monkeypatch.setattr(recording, "_job_context", lambda: job)
    return job


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, job: _FakeJob) -> _Server:
    server = _Server([202])
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        recording.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(server.handle), **kwargs),
    )
    monkeypatch.setattr(recording, "_retry_delay", lambda attempt: 0.0)
    return server


def _start(session: Any, **overrides: Any) -> None:
    kwargs = dict(config=_config(), session_id="RM_1", trace_id=_TRACE_ID, session_start_ms=_SESSION_START_MS)
    kwargs.update(overrides)
    asyncio.run(recording.start_recording(session, **kwargs))


def _ogg(tmp_path: Path, data: bytes = b"OggS-recording") -> Path:
    path = tmp_path / "audio.ogg"
    path.write_bytes(data)
    return path


class TestReusesLiveKitsRecorder:
    def test_uploads_livekits_file_once_closed_without_deleting_it(self, server: _Server, tmp_path: Path) -> None:
        recorder = _FakeRecorder(_ogg(tmp_path))
        session = _session(recorder)

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert recorder.closed == 1, "LiveKit's session close can time out before the file is complete"
        assert len(server.requests) == 1
        assert server.requests[0].content == b"OggS-recording"
        assert recorder.output_path.exists(), "LiveKit still uploads its own file"

    def test_a_file_still_being_written_is_finished_first(self, server: _Server, tmp_path: Path) -> None:
        recorder = _FakeRecorder(_ogg(tmp_path, b"half"))

        async def finish_writing() -> None:
            recorder.output_path.write_bytes(b"half and the rest")  # type: ignore[union-attr]

        recorder.aclose = finish_writing  # type: ignore[method-assign]
        session = _session(recorder)

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert server.requests[0].content == b"half and the rest"

    def test_livekits_recorder_is_reused_before_it_has_started_writing(
        self, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(_FakeRecorder(None)))
        livekits = _FakeRecorder(_ogg(tmp_path), recording=False)
        session = _session(livekits)

        _start(session)

        assert getattr(session, recording._RECORDING_FIELD).recorder is livekits, "start() starts it concurrently"


class TestOwnRecorder:
    def test_closes_uploads_and_removes_its_temp_dir(self, server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
        created: List[_FakeRecorder] = []

        async def start_own(session: Any, path: Path) -> _FakeRecorder:
            path.write_bytes(b"own-ogg")
            created.append(_FakeRecorder(path))
            return created[0]

        monkeypatch.setattr(recording, "_start_own_recorder", start_own)
        session = _session()

        _start(session)
        tempdir = getattr(session, recording._RECORDING_FIELD).tempdir
        asyncio.run(recording.finish_recording(session))

        assert created[0].closed == 1
        assert server.requests[0].content == b"own-ogg"
        assert not os.path.exists(tempdir)
        assert not hasattr(session, recording._RECORDING_FIELD)

    def test_a_session_without_audio_io_is_not_recorded(self, server: _Server, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(None))
        session = _session()

        _start(session)

        assert not hasattr(session, recording._RECORDING_FIELD)

    def test_a_failing_close_never_raises_and_still_cleans_up(
        self, server: _Server, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorder = _FakeRecorder(None)
        recorder.fail_close = True
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(recorder))
        session = _session()

        _start(session)
        tempdir = getattr(session, recording._RECORDING_FIELD).tempdir
        asyncio.run(recording.finish_recording(session))

        assert server.requests == []
        assert not os.path.exists(tempdir)


class TestJobShutdown:
    def test_the_job_shutdown_waits_for_the_upload(self, server: _Server, job: _FakeJob, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_job_recordings(job))

        assert len(server.requests) == 1, "a session never closed through _aclose_impl is still sent"

    def test_close_then_shutdown_sends_once(self, server: _Server, job: _FakeJob, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))
        _start(session)

        async def close_then_shut_down() -> None:
            recording.send_recording(session)
            await recording.finish_job_recordings(job)

        asyncio.run(close_then_shut_down())

        assert len(server.requests) == 1

    def test_own_recorder_files_live_in_the_job_session_directory(
        self, server: _Server, job: _FakeJob, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(_FakeRecorder(None)))
        session = _session()

        _start(session)

        tempdir = Path(getattr(session, recording._RECORDING_FIELD).tempdir)
        assert tempdir.parent == job.session_directory

    def test_a_recorder_that_fails_to_start_leaves_no_temp_dir(
        self, server: _Server, job: _FakeJob, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def broken(session: Any, path: Path) -> Any:
            raise RuntimeError("no encoder")

        monkeypatch.setattr(recording, "_start_own_recorder", broken)
        session = _session()

        _start(session)

        assert not hasattr(session, recording._RECORDING_FIELD)
        assert list(job.session_directory.iterdir()) == []
        assert not getattr(job, recording._JOB_RECORDINGS_FIELD, None)


class TestUploadRequest:
    def test_carries_the_contract_headers(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        request = server.requests[0]
        assert str(request.url) == _URL
        assert request.headers["x-api-key"] == "key-1"
        assert request.headers["x-audio-session-id"] == "RM_1"
        assert request.headers["x-audio-trace-id"] == format(_TRACE_ID, "032x")
        assert request.headers["x-audio-recording-start-ms"] == str(_SESSION_START_MS + 250)
        assert request.headers["x-audio-session-start-ms"] == str(_SESSION_START_MS)
        assert request.headers["content-type"] == "audio/ogg"

    def test_without_a_session_start_the_two_clocks_coincide(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session, session_start_ms=None)
        asyncio.run(recording.finish_recording(session))

        headers = server.requests[0].headers
        assert headers["x-audio-session-start-ms"] == headers["x-audio-recording-start-ms"]

    def test_a_server_error_is_retried(self, server: _Server, tmp_path: Path) -> None:
        server.statuses = [503, 202]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(server.requests) == 2

    def test_retries_stop_after_three_as_in_livekit(self, server: _Server, tmp_path: Path) -> None:
        server.statuses = [503]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(server.requests) == 4

    def test_a_failed_connection_is_retried(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        async def refuse_first(request: httpx.Request) -> httpx.Response:
            server.requests.append(request)
            if len(server.requests) == 1:
                raise httpx.ConnectError("refused", request=request)
            return httpx.Response(202)

        server.handle = refuse_first  # type: ignore[method-assign]
        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(server.requests) == 2

    def test_a_client_error_is_not_retried(self, server: _Server, tmp_path: Path) -> None:
        server.statuses = [410]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(server.requests) == 1

    def test_a_hung_attempt_is_abandoned_and_not_resent(
        self, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(recording, "TOTAL_TIMEOUT_SECONDS", 0.2)
        server.delay = 5.0
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        began = time.monotonic()
        asyncio.run(recording.finish_recording(session))

        assert time.monotonic() - began < 2.0
        assert len(server.requests) == 1, "the server may have received it"

    def test_the_upload_is_not_traced(self, server: _Server, tmp_path: Path) -> None:
        from opentelemetry import context as otel_context
        from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY

        suppressed: List[Any] = []
        server_handle = server.handle

        async def note_suppression(request: httpx.Request) -> httpx.Response:
            suppressed.append(otel_context.get_value(_SUPPRESS_INSTRUMENTATION_KEY))
            return await server_handle(request)

        server.handle = note_suppression  # type: ignore[method-assign]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert suppressed == [True]

    def test_a_missing_file_sends_nothing(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(tmp_path / "never-written.ogg"))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert server.requests == []


def _notices(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [record.getMessage() for record in caplog.records if record.name == NOTICE_LOGGER_NAME]


class TestLostRecordingIsVisible:
    """A lost recording is reported once, outside debug mode too."""

    @pytest.mark.parametrize(
        "status, reason",
        [
            (401, "status 401 Unauthorized"),
            (413, "status 413 Request Entity Too Large"),
            (503, "status 503 Service Unavailable"),
        ],
    )
    def test_a_refused_upload(
        self, server: _Server, tmp_path: Path, caplog: pytest.LogCaptureFixture, status: int, reason: str
    ) -> None:
        server.statuses = [status]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        (notice,) = _notices(caplog)
        assert reason in notice
        assert "session_id=RM_1" in notice

    @pytest.mark.parametrize("statuses", [[202], [503, 202], [410]])
    def test_nothing_is_said_when_nothing_is_lost(
        self, server: _Server, tmp_path: Path, caplog: pytest.LogCaptureFixture, statuses: List[int]
    ) -> None:
        server.statuses = statuses
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert _notices(caplog) == []

    @pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.LocalProtocolError("bad header key-1")])
    def test_a_transport_failure_never_shows_the_api_key(
        self, server: _Server, tmp_path: Path, caplog: pytest.LogCaptureFixture, error: httpx.HTTPError
    ) -> None:
        async def fail(request: httpx.Request) -> httpx.Response:
            raise error

        server.handle = fail  # type: ignore[method-assign]
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        (notice,) = _notices(caplog)
        assert type(error).__name__ in notice
        assert "key-1" not in notice

    @pytest.mark.parametrize("hangs", ["close", "upload", "retries"])
    def test_giving_up_at_the_total_limit(
        self,
        server: _Server,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        hangs: str,
    ) -> None:
        monkeypatch.setattr(recording, "TOTAL_TIMEOUT_SECONDS", 0.3)
        recorder = _FakeRecorder(_ogg(tmp_path))
        if hangs == "close":
            recorder.aclose = lambda: asyncio.sleep(5)  # type: ignore[assignment,method-assign,return-value]
        elif hangs == "upload":
            server.delay = 5.0
        else:
            server.statuses = [503]
            monkeypatch.setattr(recording, "_retry_delay", lambda attempt: 0.2)
        session = _session(recorder)

        _start(session)
        began = time.monotonic()
        asyncio.run(recording.finish_recording(session))

        assert time.monotonic() - began < 2.0
        (notice,) = _notices(caplog)
        assert "gave up" in notice
        assert "session_id=RM_1" in notice

    def test_a_missing_file(self, server: _Server, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        session = _session(_FakeRecorder(tmp_path / "never-written.ogg"))

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(_notices(caplog)) == 1

    @pytest.mark.parametrize("stage", ["start", "close"])
    def test_a_broken_recorder(
        self, server: _Server, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stage: str
    ) -> None:
        recorder = _FakeRecorder(None)
        recorder.fail_close = True

        async def start_own(session: Any, path: Path) -> Any:
            if stage == "start":
                raise RuntimeError("no encoder")
            return recorder

        monkeypatch.setattr(recording, "_start_own_recorder", start_own)
        session = _session()

        _start(session)
        asyncio.run(recording.finish_recording(session))

        assert len(_notices(caplog)) == 1


class TestNotRecorded:
    def test_without_a_session_id_nothing_is_sent(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session, session_id="")
        asyncio.run(recording.finish_recording(session))

        assert server.requests == []

    def test_an_attached_recorder_never_labelled_sends_nothing_but_is_cleaned_up(
        self, server: _Server, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        own = _FakeRecorder(None)
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(own))
        session = _session()

        asyncio.run(recording.attach_recorder(session, _config()))
        tempdir = getattr(session, recording._RECORDING_FIELD).tempdir
        asyncio.run(recording.finish_recording(session))

        assert server.requests == []
        assert own.closed == 1
        assert not os.path.exists(tempdir)

    def test_a_session_other_than_the_jobs_primary(self, server: _Server, job: _FakeJob, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))
        job._primary_agent_session = _session()  # type: ignore[attr-defined]

        _start(session)

        assert not hasattr(session, recording._RECORDING_FIELD)

    def test_the_jobs_primary_session_is(self, server: _Server, job: _FakeJob, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))
        job._primary_agent_session = session  # type: ignore[attr-defined]

        _start(session)

        assert hasattr(session, recording._RECORDING_FIELD)

    def test_without_an_endpoint(self, server: _Server, tmp_path: Path) -> None:
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session, config=SimpleNamespace(audio_endpoint=lambda: None, audio_api_key="key-1"))

        assert not hasattr(session, recording._RECORDING_FIELD)

    def test_outside_a_job(self, server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(recording, "_job_context", lambda: None)
        session = _session(_FakeRecorder(_ogg(tmp_path)))

        _start(session)

        assert not hasattr(session, recording._RECORDING_FIELD)

    def test_finish_without_start_is_a_no_op(self, server: _Server) -> None:
        asyncio.run(recording.finish_recording(_session()))

        assert server.requests == []


class TestConfig:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("NETRA_API_KEY", "NETRA_HEADERS", "NETRA_AUDIO_ENDPOINT"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("NETRA_OTLP_ENDPOINT", "https://api.example/telemetry")

    def test_the_endpoint_is_the_recording_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NETRA_API_KEY", "key-1")
        config = Config()

        assert config.audio_endpoint() == "https://api.example/telemetry/v1/audio/recording"
        assert config.audio_api_key == "key-1"

    def test_an_x_api_key_header_is_the_credential(self) -> None:
        config = Config(headers={"X-Api-Key": "from-header"})

        assert config.audio_api_key == "from-header"
        assert config.audio_capture_enabled is True

    def test_an_authorization_header_alone_does_not_enable_recording(self) -> None:
        config = Config(headers={"Authorization": "Bearer x"})

        assert config.audio_endpoint() is None

    def test_the_endpoint_override_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NETRA_API_KEY", "key-1")
        monkeypatch.setenv("NETRA_AUDIO_ENDPOINT", "https://other.example/rec")

        assert Config().audio_endpoint() == "https://other.example/rec"

    @pytest.mark.parametrize("override", [None, "https://other.example/rec"])
    def test_no_recording_when_content_tracing_is_off(
        self, monkeypatch: pytest.MonkeyPatch, override: Optional[str]
    ) -> None:
        monkeypatch.setenv("NETRA_API_KEY", "key-1")
        if override:
            monkeypatch.setenv("NETRA_AUDIO_ENDPOINT", override)

        assert Config(trace_content=False).audio_capture_enabled is False


def _returning(value: Any) -> Any:
    async def factory(session: Any, path: Path) -> Any:
        return value

    return factory


class TestRealRecorderIO:
    """Runs livekit-agents' own RecorderIO through _start_own_recorder, so an API change fails here."""

    def test_writes_a_stereo_file_of_the_call(self, tmp_path: Path) -> None:
        pytest.importorskip("livekit.agents.voice.recorder_io")
        av = pytest.importorskip("av")
        np = pytest.importorskip("numpy")
        from livekit import rtc
        from livekit.agents.voice import io

        rate, frame_ms = 48000, 20
        samples = rate * frame_ms // 1000

        def tone() -> rtc.AudioFrame:
            pcm = (np.sin(np.arange(samples) / 10) * 8000).astype(np.int16)
            return rtc.AudioFrame(data=pcm.tobytes(), sample_rate=rate, num_channels=1, samples_per_channel=samples)

        class Mic(io.AudioInput):
            def __init__(self) -> None:
                super().__init__(label="mic")

            async def __anext__(self) -> rtc.AudioFrame:
                await asyncio.sleep(frame_ms / 1000)
                return tone()

        class Speaker(io.AudioOutput):
            def __init__(self) -> None:
                super().__init__(label="speaker", capabilities=io.AudioOutputCapabilities(pause=False))
                self.captured = 0.0

            async def capture_frame(self, frame: rtc.AudioFrame) -> None:
                await super().capture_frame(frame)
                self.captured += frame.duration

            def flush(self) -> None:
                super().flush()
                self.on_playback_finished(playback_position=self.captured, interrupted=False)

            def clear_buffer(self) -> None:
                pass

        async def call() -> Path:
            session = SimpleNamespace(input=SimpleNamespace(audio=Mic()), output=SimpleNamespace(audio=Speaker()))
            path = tmp_path / "call.ogg"
            recorder = await recording._start_own_recorder(session, path)  # type: ignore[arg-type]
            assert recorder is not None and recorder.recording

            async def listen() -> None:
                async for _ in session.input.audio:
                    pass

            listener = asyncio.ensure_future(listen())
            for _ in range(25):  # 0.5 s of agent speech
                await session.output.audio.capture_frame(tone())
            session.output.audio.flush()
            await asyncio.sleep(1.0)
            listener.cancel()
            await recorder.aclose()
            return path

        path = asyncio.run(call())

        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            assert stream.channels == 2
            seconds = sum(frame.samples for frame in container.decode(stream)) / stream.rate
        assert 0.8 < seconds < 2.0


def _wrapped(order: List[str], name: str, error: Optional[Exception] = None) -> Any:
    async def call(*args: Any, **kwargs: Any) -> str:
        order.append(name)
        if error is not None:
            raise error
        return name

    return call


@pytest.fixture
def order(server: _Server, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Records flushes, uploads and LiveKit's own steps in the order they happen."""
    from netra.instrumentation.libraries.livekit import wrappers

    seen: List[str] = []
    server_handle = server.handle

    async def record_upload(request: httpx.Request) -> httpx.Response:
        seen.append("upload")
        return await server_handle(request)

    server.handle = record_upload  # type: ignore[method-assign]
    monkeypatch.setattr(
        wrappers.trace,
        "get_tracer_provider",
        lambda: SimpleNamespace(force_flush=lambda timeout: seen.append("flush") or True),
    )
    return seen


class TestJobHooks:
    """Where the job's end sends the recording and exports spans, relative to LiveKit's own steps."""

    def test_session_end_flushes_spans_then_uploads_alongside_livekit(
        self, job: _FakeJob, order: List[str], tmp_path: Path
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        _start(_session(_FakeRecorder(_ogg(tmp_path))))

        result = asyncio.run(wrappers.wrap_job_session_end(_wrapped(order, "livekit"), job, (), {}))

        assert result == "livekit"
        assert order[0] == "flush", "a shutdown cut short must cost only the audio"
        assert sorted(order[1:]) == ["livekit", "upload"]

    def test_session_end_still_uploads_when_livekits_own_step_fails(
        self, job: _FakeJob, order: List[str], tmp_path: Path
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        _start(_session(_FakeRecorder(_ogg(tmp_path))))

        with pytest.raises(RuntimeError, match="cloud down"):
            asyncio.run(
                wrappers.wrap_job_session_end(_wrapped(order, "livekit", RuntimeError("cloud down")), job, (), {})
            )

        assert "upload" in order

    def test_cleanup_flushes_the_jobs_last_spans_before_livekit_removes_its_files(
        self, job: _FakeJob, order: List[str]
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        asyncio.run(wrappers.wrap_job_cleanup(_wrapped(order, "livekit cleanup"), job, (), {}))

        assert order == ["flush", "livekit cleanup"]

    def test_a_slow_flush_is_not_waited_for_past_its_limit(
        self, job: _FakeJob, order: List[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        release = threading.Event()
        flushed = threading.Event()

        def slow_flush(timeout: int) -> bool:
            release.wait(10)
            flushed.set()
            return True

        monkeypatch.setattr(wrappers, "_FLUSH_TIMEOUT_MILLIS", 100)
        monkeypatch.setattr(wrappers.trace, "get_tracer_provider", lambda: SimpleNamespace(force_flush=slow_flush))
        _start(_session(_FakeRecorder(_ogg(tmp_path))))

        began = time.monotonic()
        # asyncio.run would also wait here for a ``to_thread`` worker left behind.
        asyncio.run(wrappers.wrap_job_session_end(_wrapped(order, "livekit"), job, (), {}))
        elapsed = time.monotonic() - began
        still_sending = not flushed.is_set()
        release.set()

        assert elapsed < 3.0
        assert still_sending
        assert sorted(order) == ["livekit", "upload"]
        assert flushed.wait(2), "the abandoned flush still finishes"

    def test_a_failing_flush_is_not_waited_out(
        self, job: _FakeJob, order: List[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        def broken(timeout: int) -> bool:
            raise RuntimeError("exporter died")

        monkeypatch.setattr(wrappers.trace, "get_tracer_provider", lambda: SimpleNamespace(force_flush=broken))

        began = time.monotonic()
        asyncio.run(wrappers.wrap_job_cleanup(_wrapped(order, "livekit cleanup"), job, (), {}))

        assert time.monotonic() - began < 2.0
        assert order == ["livekit cleanup"]

    def test_the_recorder_is_attached_before_the_first_activity(
        self, job: _FakeJob, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        steps: List[str] = []

        async def start_own(session: Any, path: Path) -> _FakeRecorder:
            steps.append("recorder")
            return _FakeRecorder(path)

        monkeypatch.setattr(recording, "_start_own_recorder", start_own)
        monkeypatch.setattr(
            wrappers,
            "get_active_config",
            lambda: SimpleNamespace(audio_capture_enabled=True, audio_endpoint=lambda: _URL, audio_api_key="k"),
        )
        session = _session()

        asyncio.run(wrappers.wrap_update_activity_task(_wrapped(steps, "on_enter"), session, (None, "agent"), {}))

        assert steps == ["recorder", "on_enter"]

    def test_a_handoff_attaches_nothing(self, job: _FakeJob, monkeypatch: pytest.MonkeyPatch) -> None:
        from netra.instrumentation.libraries.livekit import wrappers

        steps: List[str] = []
        monkeypatch.setattr(recording, "_start_own_recorder", _returning(_FakeRecorder(None)))
        monkeypatch.setattr(
            wrappers,
            "get_active_config",
            lambda: SimpleNamespace(audio_capture_enabled=True, audio_endpoint=lambda: _URL, audio_api_key="k"),
        )
        session = _session()

        async def handoff() -> None:
            previous = asyncio.ensure_future(asyncio.sleep(0))
            await wrappers.wrap_update_activity_task(_wrapped(steps, "next agent"), session, (previous, "agent"), {})

        asyncio.run(handoff())

        assert not hasattr(session, recording._RECORDING_FIELD)
