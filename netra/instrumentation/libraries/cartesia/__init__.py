from importlib import import_module
from typing import Any, Callable, Collection, Tuple

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.trace import Tracer, get_tracer
from wrapt import wrap_function_wrapper

from netra.instrumentation.libraries.cartesia.version import __version__
from netra.instrumentation.libraries.cartesia.wrappers import (
    async_stt_wrapper,
    async_tts_wrapper,
    async_tts_ws_close_wrapper,
    async_tts_ws_request_wrapper,
    async_tts_ws_send_wrapper,
    async_voice_changer_wrapper,
    stt_wrapper,
    stt_ws_wrapper,
    tts_bytes_wrapper,
    tts_ws_close_wrapper,
    tts_ws_context_wrapper,
    tts_ws_event_wrapper,
    tts_ws_request_wrapper,
    tts_ws_send_wrapper,
    tts_ws_wrapper,
    voice_changer_wrapper,
)
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_instruments = ("cartesia >= 2.0.17",)


# (module, class, method, wrapper factory)
_WrappedMethod = Tuple[str, str, str, Callable[[Tracer], Callable[..., Any]]]

_CLIENT_METHODS: Tuple[_WrappedMethod, ...] = (
    ("cartesia.tts.client", "TtsClient", "bytes", tts_bytes_wrapper),
    ("cartesia.tts.client", "TtsClient", "sse", tts_bytes_wrapper),
    ("cartesia.tts.socket_client", "TtsClientWithWebsocket", "websocket", tts_ws_wrapper),
    ("cartesia.stt.client", "SttClient", "transcribe", stt_wrapper),
    ("cartesia.stt.socket_client", "SttClientWithWebsocket", "websocket", stt_ws_wrapper),
    ("cartesia.voice_changer.client", "VoiceChangerClient", "bytes", voice_changer_wrapper),
)

# Newer releases moved the methods to ``cartesia.resources``. ``bytes`` isn't listed because it
# calls ``generate``, and ``sse`` is because it is a second attribute for ``generate_sse``.
# The speech-to-text websockets have a different API there and are not traced.
_RESOURCE_METHODS: Tuple[_WrappedMethod, ...] = (
    ("cartesia.resources.tts", "TTSResource", "generate", tts_bytes_wrapper),
    ("cartesia.resources.tts", "TTSResource", "generate_sse", tts_bytes_wrapper),
    ("cartesia.resources.tts", "TTSResource", "sse", tts_bytes_wrapper),
    ("cartesia.resources.tts", "BackcompatTTSResourceConnection", "send", tts_ws_send_wrapper),
    ("cartesia.lib._tts", "TTSResourceConnection", "send", tts_ws_request_wrapper),
    ("cartesia.lib._tts", "TTSResourceConnection", "parse_event", tts_ws_event_wrapper),
    ("cartesia.lib._tts", "TTSResourceConnection", "context", tts_ws_context_wrapper),
    ("cartesia.lib._tts", "TTSResourceConnection", "close", tts_ws_close_wrapper),
    ("cartesia.resources.tts", "AsyncTTSResource", "generate", async_tts_wrapper),
    ("cartesia.resources.tts", "AsyncTTSResource", "generate_sse", async_tts_wrapper),
    ("cartesia.resources.tts", "AsyncTTSResource", "sse", async_tts_wrapper),
    ("cartesia.resources.tts", "AsyncBackcompatTTSResourceConnection", "send", async_tts_ws_send_wrapper),
    ("cartesia.lib._tts", "AsyncTTSResourceConnection", "send", async_tts_ws_request_wrapper),
    ("cartesia.lib._tts", "AsyncTTSResourceConnection", "parse_event", tts_ws_event_wrapper),
    ("cartesia.lib._tts", "AsyncTTSResourceConnection", "context", tts_ws_context_wrapper),
    ("cartesia.lib._tts", "AsyncTTSResourceConnection", "close", async_tts_ws_close_wrapper),
    ("cartesia.resources.stt.stt", "STTResource", "transcribe", stt_wrapper),
    ("cartesia.resources.stt.stt", "AsyncSTTResource", "transcribe", async_stt_wrapper),
    ("cartesia.resources.voice_changer", "VoiceChangerResource", "generate", voice_changer_wrapper),
    ("cartesia.resources.voice_changer", "AsyncVoiceChangerResource", "generate", async_voice_changer_wrapper),
)


def _wrapped_methods() -> Tuple[_WrappedMethod, ...]:
    """Return the methods to wrap in the installed release."""
    try:
        import_module("cartesia.resources")
    except ImportError:
        return _CLIENT_METHODS
    return _RESOURCE_METHODS


# The exported OpenTelemetry scope name is a wire contract -- dashboards and
# backend queries key off it -- so it is pinned here rather than derived from
# ``__name__``, which would silently change the moment this file moves.
_TRACER_NAME = "netra.instrumentation.cartesia"


class NetraCartesiaInstrumentor(BaseInstrumentor):  # type: ignore[misc]
    """
    Custom Cartesia instrumentor for Netra SDK:
    """

    def instrumentation_dependencies(self) -> Collection[str]:
        """
        Return the instrument dependencies for this instrumentor.
        """
        return _instruments

    def _instrument(self, **kwargs: Any) -> None:
        """
        Instrument the Cartesia client methods.
        """
        try:
            tracer_provider = kwargs.get("tracer_provider")
            tracer = get_tracer(_TRACER_NAME, __version__, tracer_provider)
        except Exception as e:  # pragma: no cover - defensive
            logger.error(f"Failed to initialize Cartesia tracer: {e}")
            return

        is_traced = False
        for module, class_name, method, wrapper_factory in _wrapped_methods():
            try:
                wrap_function_wrapper(module, f"{class_name}.{method}", wrapper_factory(tracer))
                is_traced = True
            except (AttributeError, ImportError) as e:
                # Not every release has every method.
                logger.debug("Failed to instrument Cartesia %s.%s: %s", class_name, method, e)
        if not is_traced:
            raise ImportError("no API to trace found in the installed cartesia package")

    def _uninstrument(self, **kwargs: Any) -> None:
        """
        Uninstrument the Cartesia client methods.
        """
        for module, class_name, method, _ in _wrapped_methods():
            try:
                unwrap(getattr(import_module(module), class_name), method)
            except (AttributeError, ImportError) as e:
                logger.debug("Failed to uninstrument Cartesia %s.%s: %s", class_name, method, e)
