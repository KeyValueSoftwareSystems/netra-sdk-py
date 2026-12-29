"""Records each LiveKit call as one stereo Ogg (caller ch0, agent ch1) and uploads it when the session closes."""

from __future__ import annotations

import asyncio
import random
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Set, Tuple

import httpx
from opentelemetry import context as otel_context
from opentelemetry.context import _SUPPRESS_INSTRUMENTATION_KEY

from netra.netra_logger import get_logger

if TYPE_CHECKING:
    from livekit.agents import AgentSession

    from netra.config import Config

logger = get_logger(__name__)

# The session attribute the per-call recording state is kept on.
_RECORDING_FIELD = "_netra_recording"
# The job context attribute listing the job's recordings, for its shutdown to wait on.
_JOB_RECORDINGS_FIELD = "_netra_recordings"

# The job's shutdown waits for the upload, so closing the file and every attempt share one limit.
TOTAL_TIMEOUT_SECONDS = 120.0
# As livekit-agents uploads its own recording (telemetry/traces.py): 30 s to connect, three
# retries with jittered backoff capped at 8 s.
CONNECT_TIMEOUT_SECONDS = 30.0
_UPLOAD_RETRIES = 3

# The backend's answer for a Netra simulation call, whose audio it already has.
_STATUS_NOT_WANTED = 410

# Speech needs no more; it keeps a 15-minute call near 3.6 MB instead of ~10 MB at the default.
_OWN_RECORDER_BIT_RATE = 32_000

# Strong references to uploads in flight, so the loop cannot drop them.
_in_flight: Set["asyncio.Task[None]"] = set()

_RECORDING_FILE_NAME = "audio.ogg"
_CONTENT_TYPE = "audio/ogg"

HEADER_API_KEY = "x-api-key"
HEADER_SESSION_ID = "x-audio-session-id"
HEADER_TRACE_ID = "x-audio-trace-id"
HEADER_RECORDING_START_MS = "x-audio-recording-start-ms"
HEADER_SESSION_START_MS = "x-audio-session-start-ms"


@dataclass
class _Recording:
    """One call's recorder, and where to send its file once ``start()`` has labelled it."""

    recorder: Any
    owned: bool
    tempdir: Optional[str]
    url: str
    api_key: str
    # Filled in by ``start_recording`` once ``start()`` has returned; unlabelled, nothing is sent.
    session_id: str = ""
    trace_id: Optional[int] = None
    session_start_ms: Optional[int] = None
    task: Optional["asyncio.Task[None]"] = None


async def attach_recorder(session: "AgentSession", config: "Config") -> None:
    """Record the session from before its first activity, as LiveKit attaches its own; never raises."""
    # Attached any later, a greeting spoken from ``on_enter`` already plays through the bare output:
    # it is missing from the file, its caption is cut short, and an interrupted one leaves the history.
    try:
        await _attach(session, config)
    except Exception:
        logger.notice("netra.livekit: could not start recording the call", exc_info=True)


async def _attach(session: "AgentSession", config: "Config") -> None:
    """Reuse LiveKit's recorder or start our own, and keep the state on the session."""
    url = config.audio_endpoint()
    api_key = config.audio_api_key
    if not url or not api_key or getattr(session, _RECORDING_FIELD, None) is not None:
        return
    job_ctx = _job_context()
    if job_ctx is None:
        # RecorderIO needs a job and a room; eval mode and direct library use have neither.
        return
    if getattr(job_ctx, "_primary_agent_session", session) is not session:
        # As LiveKit records only the primary session: every session of a room shares its session id,
        # and the backend keeps one recording per session id.
        logger.debug("netra.livekit: not the job's primary session; it is not recorded")
        return
    # Known gap: with LiveKit redaction on, this still uploads the unredacted audio; how to honour it
    # is still to be decided.

    recorder = getattr(session, "_recorder_io", None)
    owned = False
    tempdir: Optional[str] = None
    if recorder is None:
        # The customer has LiveKit recording off. Never turn it on with ``record=``:
        # that would also upload the call to the customer's LiveKit Cloud project.
        try:
            tempdir = await asyncio.to_thread(_make_tempdir, getattr(job_ctx, "session_directory", None))
            recorder = await _start_own_recorder(session, Path(tempdir) / _RECORDING_FILE_NAME)
        except Exception:
            logger.notice("netra.livekit: could not start recording the call", exc_info=True)
            recorder = None
        if recorder is None:
            if tempdir:
                await asyncio.to_thread(shutil.rmtree, tempdir, True)
            return
        owned = True

    state = _Recording(recorder=recorder, owned=owned, tempdir=tempdir, url=url, api_key=api_key)
    setattr(session, _RECORDING_FIELD, state)
    _remember_for_job(job_ctx, state)
    logger.debug("netra.livekit: recording the call (own recorder=%s)", owned)


async def start_recording(
    session: "AgentSession",
    *,
    config: "Config",
    session_id: str,
    trace_id: int,
    session_start_ms: Optional[int],
) -> None:
    """Label the started session's recording with its ids, attaching one first if none is."""
    if getattr(session, _RECORDING_FIELD, None) is None:
        # Only when the hook before the first activity did not run.
        await attach_recorder(session, config)
    state: Optional[_Recording] = getattr(session, _RECORDING_FIELD, None)
    if state is None:
        return
    if not session_id:
        logger.debug("netra.livekit: no session id; the call recording will not be sent")
        return
    state.session_id = session_id
    state.trace_id = trace_id
    state.session_start_ms = session_start_ms
    logger.debug("netra.livekit: recording session_id=%s (own recorder=%s)", session_id, state.owned)


def send_recording(session: "AgentSession") -> None:
    """Start closing and uploading the call's recording in the background; never raises."""
    state: Optional[_Recording] = getattr(session, _RECORDING_FIELD, None)
    if state is None:
        return
    try:
        delattr(session, _RECORDING_FIELD)
    except AttributeError:
        pass
    _begin(state)


async def finish_recording(session: "AgentSession") -> None:
    """Send the call's recording and wait until it is sent or given up on; never raises."""
    state: Optional[_Recording] = getattr(session, _RECORDING_FIELD, None)
    send_recording(session)
    if state is not None and state.task is not None:
        await asyncio.shield(state.task)


def _begin(state: _Recording) -> "asyncio.Task[None]":
    """Start the state's close-and-upload once and return its task."""
    if state.task is None:
        state.task = asyncio.ensure_future(_close_and_upload(state))
        _in_flight.add(state.task)
        state.task.add_done_callback(_in_flight.discard)
    return state.task


async def finish_job_recordings(job_ctx: Any) -> None:
    """Send every recording of the job and wait for them; the job's shutdown awaits this."""
    # Starts any not yet started, for a session that was never closed through ``_aclose_impl``.
    states = getattr(job_ctx, _JOB_RECORDINGS_FIELD, None) or []
    tasks = [_begin(state) for state in states]
    if tasks:
        await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))


def _remember_for_job(job_ctx: Any, state: _Recording) -> None:
    """List the recording on its job, so the job's shutdown waits for its upload."""
    try:
        states = getattr(job_ctx, _JOB_RECORDINGS_FIELD, None)
        if states is None:
            states = []
            setattr(job_ctx, _JOB_RECORDINGS_FIELD, states)
        states.append(state)
    except Exception:
        logger.debug("netra.livekit: could not list the recording on its job", exc_info=True)


async def _close_and_upload(state: _Recording) -> None:
    """Close the recorder, upload the file, and clean up, within the total limit. Never raises."""
    # Untraced, as the old audio sender was: the upload would otherwise be a span in the call's own trace.
    token = otel_context.attach(otel_context.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
    try:
        await asyncio.wait_for(_close_then_upload(state), timeout=TOTAL_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        logger.notice(
            "netra.livekit: the call recording was not uploaded (gave up after %d s) session_id=%s",
            TOTAL_TIMEOUT_SECONDS,
            state.session_id,
        )
    except Exception:
        logger.notice("netra.livekit: the call recording could not be sent", exc_info=True)
    finally:
        if state.tempdir:
            await asyncio.to_thread(shutil.rmtree, state.tempdir, True)
        otel_context.detach(token)


async def _close_then_upload(state: _Recording) -> None:
    """Upload the file once its recorder has finished writing it."""
    # LiveKit's own recorder too: its session close can time out with the file half written. When it
    # is already closed this returns at once.
    await state.recorder.aclose()
    await _upload(state)


async def _start_own_recorder(session: "AgentSession", path: Path) -> Any:
    """Wrap the session's audio I/O in a RecorderIO writing to *path*, or return None."""
    audio_in = session.input.audio
    audio_out = session.output.audio
    if audio_in is None or audio_out is None:
        logger.debug("netra.livekit: the session has no audio input or output; nothing to record")
        return None

    from livekit.agents.voice.recorder_io import RecorderIO

    recorder = RecorderIO(agent_session=session, bit_rate=_OWN_RECORDER_BIT_RATE)
    # The setters re-point a running session: input restarts its forward task, and
    # every new reply reads ``session.output.audio`` afresh.
    session.input.audio = recorder.record_input(audio_in)
    session.output.audio = recorder.record_output(audio_out)
    await recorder.start(output_path=path)
    return recorder


async def _upload(state: _Recording) -> None:
    """POST the recording, retrying the way livekit-agents retries its own."""
    if not state.session_id or state.trace_id is None:
        logger.debug("netra.livekit: the recording was never labelled with a session; nothing sent")
        return
    path = state.recorder.output_path
    started_at = state.recorder.recording_started_at
    if path is None or started_at is None:
        logger.debug("netra.livekit: the recorder never started; no recording to send")
        return

    path = Path(path)
    body = await asyncio.to_thread(_read_if_present, path)
    if not body:
        logger.notice("netra.livekit: the call recording is missing or empty (%s); nothing sent", path)
        return

    recording_start_ms = int(started_at * 1000)
    headers = {
        HEADER_API_KEY: state.api_key,
        HEADER_SESSION_ID: state.session_id,
        HEADER_TRACE_ID: format(state.trace_id, "032x"),
        HEADER_RECORDING_START_MS: str(recording_start_ms),
        # Without the span's start the backend can only assume the two coincide.
        HEADER_SESSION_START_MS: str(state.session_start_ms or recording_start_ms),
        "Content-Type": _CONTENT_TYPE,
    }

    began = time.monotonic()
    status, failure = await _post(state.url, body, headers)
    elapsed_ms = int((time.monotonic() - began) * 1000)
    if failure is None:
        logger.info(
            "netra.livekit: sent the call recording session_id=%s bytes=%d in %d ms",
            state.session_id,
            len(body),
            elapsed_ms,
        )
    elif status == _STATUS_NOT_WANTED:
        logger.debug("netra.livekit: Netra does not need this call's recording session_id=%s", state.session_id)
    else:
        logger.notice(
            "netra.livekit: the call recording was not uploaded (%s) session_id=%s bytes=%d after %d ms",
            failure,
            state.session_id,
            len(body),
            elapsed_ms,
        )


async def _post(url: str, body: bytes, headers: Dict[str, str]) -> Tuple[Optional[int], Optional[str]]:
    """Send the request, retrying a failed connection, 429 or 5xx; return the last status and why it failed, if it did."""
    status: Optional[int] = None
    failure: Optional[str] = None
    timeout = httpx.Timeout(TOTAL_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
    # Building a client loads the CA bundle, which would block the loop for 5-30 ms.
    client = await asyncio.to_thread(httpx.AsyncClient, timeout=timeout)
    async with client:
        for attempt in range(_UPLOAD_RETRIES + 1):
            try:
                response = await client.post(url, content=body, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                failure = repr(error)
            except httpx.HTTPError as error:
                # As in livekit-agents: a request that may have reached the server is not resent.
                logger.debug("netra.livekit: the call recording upload failed: %r", error)
                # Only the type: the message of a rejected header quotes its value, which may be the API key.
                return None, type(error).__name__
            else:
                status = response.status_code
                if 200 <= status < 300:
                    return status, None
                failure = f"status {status} {response.reason_phrase}".rstrip()
                if status != 429 and status < 500:
                    return status, failure
            if attempt == _UPLOAD_RETRIES:
                break
            delay = _retry_delay(attempt)
            logger.debug("netra.livekit: recording upload failed (%s); retrying in %.1f s", failure, delay)
            await asyncio.sleep(delay)
    return status, failure


def _retry_delay(attempt: int) -> float:
    """Jittered backoff, as livekit-agents waits between its own upload attempts."""
    return random.uniform(0.0, min(2.0**attempt, 8.0))


def _read_if_present(path: Path) -> bytes:
    """Return the file's bytes, or empty when it does not exist."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return b""


def _make_tempdir(session_directory: Any) -> str:
    """Make our folder inside the job's session directory, so LiveKit's own cleanup removes it too."""
    base: Optional[Path] = Path(session_directory) if session_directory else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    return tempfile.mkdtemp(prefix="netra-", dir=base)


def _job_context() -> Any:
    """The current LiveKit job context, or None outside a job."""
    try:
        from livekit.agents import get_job_context

        return get_job_context(required=False)
    except Exception:
        return None
