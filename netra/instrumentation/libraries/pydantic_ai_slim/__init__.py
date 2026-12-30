from typing import Collection

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.trace import get_tracer

from netra.instrumentation.libraries.pydantic_ai import instrument_methods, uninstrument_methods
from netra.instrumentation.libraries.pydantic_ai_slim.version import __version__

_instruments = ("pydantic-ai-slim >= 0.5.1",)


# The exported OpenTelemetry scope name is a wire contract -- dashboards and
# backend queries key off it -- so it is pinned here rather than derived from
# ``__name__``, which would silently change the moment this file moves.
_TRACER_NAME = "netra.instrumentation.pydantic_ai_slim"


class NetraPydanticAISlimInstrumentor(BaseInstrumentor):  # type: ignore[misc]
    """
    Pydantic AI instrumentor for the ``pydantic-ai-slim`` distribution.

    It is the same library as ``pydantic-ai``, so the wrappers are shared.
    """

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):  # type: ignore[no-untyped-def]
        """Instrument Pydantic AI Agent methods and tool functions"""
        instrument_methods(get_tracer(_TRACER_NAME, __version__, kwargs.get("tracer_provider")))

    def _uninstrument(self, **kwargs):  # type: ignore[no-untyped-def]
        """Uninstrument Pydantic AI Agent methods and tool functions"""
        uninstrument_methods()
