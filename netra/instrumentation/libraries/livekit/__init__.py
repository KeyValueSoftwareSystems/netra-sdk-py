"""LiveKit voice-agent instrumentation for Netra."""

import threading
from typing import Any, Collection, Optional

from opentelemetry import trace
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.sdk import trace as trace_sdk
from wrapt import wrap_function_wrapper

from netra.config import Config, get_active_config
from netra.instrumentation.libraries.livekit.provider_binding import bind_livekit_tracer
from netra.instrumentation.libraries.livekit.trace_processor import SpanMappingProcessor
from netra.instrumentation.libraries.livekit.wrappers import (
    wrap_aclose,
    wrap_job_cleanup,
    wrap_job_session_end,
    wrap_start,
    wrap_update_activity_task,
)
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_instruments = ("livekit-agents >= 1.8.10, < 2.0.0",)

_AGENT_SESSION_MODULE = "livekit.agents.voice.agent_session"
_AGENT_SESSION_CLASS = "AgentSession"
_START_METHOD = "start"
# ``_aclose_impl`` rather than ``aclose``: see ``wrap_aclose`` for why the public
# method covers only one of the five close reasons.
_ACLOSE_METHOD = "_aclose_impl"
# wrapt resolves a dotted attribute path against the module; ``unwrap`` does not
# — see ``_uninstrument``.
_SESSION_START_METHOD = f"{_AGENT_SESSION_CLASS}.{_START_METHOD}"
_SESSION_ACLOSE_METHOD = f"{_AGENT_SESSION_CLASS}.{_ACLOSE_METHOD}"
# Runs the session's first activity inside ``start()``: the recorder is attached just before it.
_ACTIVITY_METHOD = "_update_activity_task"
_SESSION_ACTIVITY_METHOD = f"{_AGENT_SESSION_CLASS}.{_ACTIVITY_METHOD}"
# The job's session-end upload (before ``ShuttingDown``) and its cleanup (after the job's spans end).
_JOB_MODULE = "livekit.agents.job"
_JOB_CLASS = "JobContext"
_SESSION_END_METHOD = "_on_session_end"
_CLEANUP_METHOD = "_on_cleanup"
_JOB_SESSION_END_METHOD = f"{_JOB_CLASS}.{_SESSION_END_METHOD}"
_JOB_CLEANUP_METHOD = f"{_JOB_CLASS}.{_CLEANUP_METHOD}"

# Set on the provider once our processor is attached. OTel has no
# remove_span_processor, so a double registration would silently double every
# mapped attribute write; this flag is the only thing preventing that. Mirrors
# ``_netra_processors_installed`` in netra/tracer.py.
_PROCESSORS_FLAG = "_netra_livekit_processors_installed"

# Guards against double-wrapping. BaseInstrumentor.is_instrumented_by_opentelemetry
# already prevents a repeat instrument(); this covers a direct _instrument() call.
_session_hook_lock = threading.Lock()
_session_hook_installed = False


class NetraLiveKitInstrumentor(BaseInstrumentor):  # type: ignore[misc]
    """Binds livekit-agents' OTel tracer to Netra's provider and installs session hooks.

    livekit-agents already emits a full span tree (``agent_session`` →
    ``agent_turn`` → ``llm_node`` / ``tts_node`` / ``function_tool``), so this
    instrumentor mostly annotates rather than creates: its job is to make that tree
    land in Netra's pipeline, shield the providers from LiveKit's per-job telemetry
    teardown, and stamp the Netra session id on it.

    It creates exactly **one** span of its own, ``livekit-call``, which wraps the
    whole call and becomes the trace root — LiveKit's own root, ``job_entrypoint``,
    ends moments after ``session.start()`` and so cannot serve as one. See
    ``call_span.py``.

    Note on session-id scope: the id is attached for the duration of
    ``AgentSession.start`` and inherited by every task LiveKit creates during it,
    then detached. Code running in the entrypoint task *after*
    ``await session.start(...)`` therefore carries no session id — call
    ``Netra.set_session_id()`` for that, which is process-wide by design.
    """

    def instrumentation_dependencies(self) -> Collection[str]:
        """Return the package requirement this instrumentor applies to.

        Returns:
            The ``livekit-agents`` version range this instrumentation was written
            against.
        """
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        """Install the LiveKit integration.

        Each step is isolated so that a LiveKit signature change disables one
        feature rather than the whole integration — and never ``Netra.init()``.

        Args:
            **kwargs: Optional ``config`` and ``tracer_provider`` overrides.
        """
        config: Optional[Config] = kwargs.get("config") or get_active_config()
        if config is None:
            logger.warning(
                "netra.livekit: no active Netra config; LiveKit instrumentation is disabled. "
                "Call Netra.init() before instrumenting"
            )
            return

        provider = kwargs.get("tracer_provider") or trace.get_tracer_provider()

        try:
            bind_livekit_tracer(provider)
        except Exception:
            logger.exception(
                "netra.livekit: could not bind the LiveKit tracer to Netra's provider; "
                "LiveKit spans will NOT reach Netra. Session hooks are unaffected"
            )

        try:
            self._register_processors(provider, config)
        except Exception:
            logger.exception("netra.livekit: could not register span processors; lk.* mapping is disabled")

        try:
            _install_session_hook()
        except Exception:
            logger.exception("netra.livekit: could not install the session hook; netra.session_id will be missing")

        self._log_audio_decision(config)

    def _uninstrument(self, **kwargs: Any) -> None:
        """Remove the session hooks.

        Does not un-bind the tracer provider or unregister the processors: OTel
        offers no ``remove_span_processor`` and LiveKit offers no way to restore a
        previous provider. Both are documented limitations; the processors are
        inert without LiveKit spans to act on, so leaving them registered is
        harmless.

        Args:
            **kwargs: Unused.
        """
        global _session_hook_installed

        try:
            # MUST pass the class, not ``(module, "AgentSession.start")``: unwrap()
            # resolves its second argument with a single ``getattr``, which cannot
            # walk a dotted path, and it defaults to None rather than raising — so
            # the dotted form is a silent no-op that leaves the wrapper installed
            # and reports success.
            from livekit.agents.voice.agent_session import AgentSession

            # unwrap() is a no-op when the attribute is absent or unwrapped, so the
            # aclose hook not having been installed is not an error here.
            unwrap(AgentSession, _START_METHOD)
            unwrap(AgentSession, _ACLOSE_METHOD)
            unwrap(AgentSession, _ACTIVITY_METHOD)
            from livekit.agents.job import JobContext

            unwrap(JobContext, _SESSION_END_METHOD)
            unwrap(JobContext, _CLEANUP_METHOD)
        except (AttributeError, ImportError):
            logger.error("netra.livekit: failed to uninstrument %s", _AGENT_SESSION_CLASS)

        with _session_hook_lock:
            _session_hook_installed = False

    @staticmethod
    def _register_processors(provider: Any, config: Config) -> None:
        """Append this integration's span processors to *provider*.

        Called from ``_instrument()``, so it only runs when livekit-agents is
        installed and ``InstrumentSet.LIVEKIT`` is enabled — exactly the gate we
        want, without ``netra/tracer.py`` having to reimplement it.

        These are appended *after* ``BatchSpanProcessor``; see the module
        docstring in ``trace_processor.py`` for the invariant that makes it safe before
        adding a third.

        Args:
            provider: The tracer provider to register on.
            config: The active Netra config.
        """
        if not isinstance(provider, trace_sdk.TracerProvider):
            logger.warning("netra.livekit: provider is not an SDK TracerProvider; span mapping disabled")
            return
        if getattr(provider, _PROCESSORS_FLAG, False):
            return

        provider.add_span_processor(SpanMappingProcessor())
        logger.debug("netra.livekit: registered SpanMappingProcessor")

        setattr(provider, _PROCESSORS_FLAG, True)

    @staticmethod
    def _log_audio_decision(config: Config) -> None:
        """Log at INFO whether call recordings are uploaded, naming only the host."""
        try:
            if not config.audio_capture_enabled:
                logger.info(
                    "netra.livekit: call recording is OFF (content tracing is off, or no authenticated "
                    "audio endpoint resolved). Traces are unaffected"
                )
                return

            endpoint = config.audio_endpoint() or ""
            host = endpoint.split("://")[-1].split("/")[0]
            logger.info(
                "netra.livekit: call recording is ON; each call is uploaded to host %s when it ends",
                host,
            )
        except Exception:
            logger.debug("netra.livekit: could not log the call recording decision", exc_info=True)


def _install_session_hook() -> None:
    """Wrap ``AgentSession.start`` and ``AgentSession._aclose_impl``.

    ``start`` carries the session id onto the session root span; ``_aclose_impl``
    runs the per-session teardown that uploads the call recording. Each target is
    wrapped in its own ``try``/``except`` so a LiveKit signature change to one
    leaves the other working — and so a build without ``_aclose_impl`` still gets
    the session id.

    Guarded by a module flag because ``wrapt`` would otherwise double-wrap on a
    repeat ``_instrument()`` call.
    """
    global _session_hook_installed

    with _session_hook_lock:
        if _session_hook_installed:
            return

        try:
            wrap_function_wrapper(_AGENT_SESSION_MODULE, _SESSION_START_METHOD, wrap_start)
        except Exception:
            logger.exception(
                "netra.livekit: could not wrap AgentSession.start; netra.session_id will be missing "
                "from LiveKit spans"
            )
            return

        try:
            wrap_function_wrapper(_AGENT_SESSION_MODULE, _SESSION_ACLOSE_METHOD, wrap_aclose)
        except Exception:
            logger.exception(
                "netra.livekit: could not wrap AgentSession._aclose_impl; per-session teardown "
                "(call recording upload) is disabled"
            )

        for module, method, wrapper, lost in (
            (_AGENT_SESSION_MODULE, _SESSION_ACTIVITY_METHOD, wrap_update_activity_task, "a greeting from on_enter"),
            (_JOB_MODULE, _JOB_SESSION_END_METHOD, wrap_job_session_end, "the recording upload before shutdown"),
            (_JOB_MODULE, _JOB_CLEANUP_METHOD, wrap_job_cleanup, "the job's last spans"),
        ):
            try:
                wrap_function_wrapper(module, method, wrapper)
            except Exception:
                logger.exception("netra.livekit: could not wrap %s; %s may be lost", method, lost)

        _session_hook_installed = True


__all__ = ["NetraLiveKitInstrumentor"]
