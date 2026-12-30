from importlib import import_module
from typing import Any, Callable, Collection, Tuple

from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.instrumentation.utils import unwrap
from opentelemetry.trace import Tracer, get_tracer
from wrapt import wrap_function_wrapper

from netra.instrumentation.libraries.pydantic_ai.version import __version__
from netra.instrumentation.libraries.pydantic_ai.wrappers import (
    agent_iter_wrapper,
    agent_run_stream_wrapper,
    agent_run_sync_wrapper,
    agent_run_wrapper,
    model_request_prepare_wrapper,
    model_request_run_wrapper,
    model_request_stream_wrapper,
    streamed_response_iter_wrapper,
    tool_function_wrapper,
)
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_instruments = ("pydantic-ai >= 0.0.1",)


# The exported OpenTelemetry scope name is a wire contract -- dashboards and
# backend queries key off it -- so it is pinned here rather than derived from
# ``__name__``, which would silently change the moment this file moves.
_TRACER_NAME = "netra.instrumentation.pydantic_ai"


# (module, class, method, wrapper factory). Not every release has all of them.
_WRAPPED_METHODS: Tuple[Tuple[str, str, str, Callable[[Tracer], Callable[..., Any]]], ...] = (
    ("pydantic_ai.agent", "Agent", "run", agent_run_wrapper),
    ("pydantic_ai.agent", "Agent", "run_sync", agent_run_sync_wrapper),
    ("pydantic_ai.agent", "Agent", "iter", agent_iter_wrapper),
    ("pydantic_ai.agent", "Agent", "run_stream", agent_run_stream_wrapper),
    ("pydantic_ai.agent", "AgentRun", "run", agent_run_wrapper),
    ("pydantic_ai.agent", "AgentRun", "run_sync", agent_run_sync_wrapper),
    ("pydantic_ai._agent_graph", "ModelRequestNode", "_prepare_request", model_request_prepare_wrapper),
    ("pydantic_ai._agent_graph", "ModelRequestNode", "run", model_request_run_wrapper),
    ("pydantic_ai._agent_graph", "ModelRequestNode", "stream", model_request_stream_wrapper),
    ("pydantic_ai.models", "StreamedResponse", "__aiter__", streamed_response_iter_wrapper),
    ("pydantic_ai.tools", "Tool", "__call__", tool_function_wrapper),
    ("pydantic_ai.tools", "FunctionTool", "__call__", tool_function_wrapper),
    ("pydantic_ai.models.base", "Model", "request", agent_run_wrapper),
    ("pydantic_ai.models.base", "Model", "request_stream", agent_run_stream_wrapper),
)


def instrument_methods(tracer: Tracer) -> None:
    """Wrap the methods of the installed release. Shared with the ``pydantic_ai_slim`` instrumentation."""
    for module, class_name, method, wrapper_factory in _WRAPPED_METHODS:
        try:
            wrap_function_wrapper(module, f"{class_name}.{method}", wrapper_factory(tracer))
        except (AttributeError, ImportError):
            logger.debug("%s.%s is not available in this pydantic-ai version", class_name, method)


def uninstrument_methods() -> None:
    """Remove the wrappers that :func:`instrument_methods` added."""
    for module, class_name, method, _ in _WRAPPED_METHODS:
        try:
            unwrap(getattr(import_module(module), class_name), method)
        except (AttributeError, ImportError):
            logger.debug("%s.%s is not available in this pydantic-ai version", class_name, method)


class NetraPydanticAIInstrumentor(BaseInstrumentor):  # type: ignore[misc]
    """
    Custom Pydantic AI instrumentor for Netra SDK with enhanced support for:
    - Agent.run, Agent.run_sync, Agent.iter, Agent.run_stream methods
    - Tool function execution tracing
    - OpenTelemetry semantic conventions for Generative AI
    - Integration with Netra tracing and monitoring
    """

    def instrumentation_dependencies(self) -> Collection[str]:
        return _instruments

    def _instrument(self, **kwargs):  # type: ignore[no-untyped-def]
        """Instrument Pydantic AI Agent methods and tool functions"""
        tracer_provider = kwargs.get("tracer_provider")
        tracer = get_tracer(_TRACER_NAME, __version__, tracer_provider)
        instrument_methods(tracer)

    def _uninstrument(self, **kwargs):  # type: ignore[no-untyped-def]
        """Uninstrument Pydantic AI Agent methods and tool functions"""
        uninstrument_methods()


def should_suppress_instrumentation() -> bool:
    """Check if instrumentation should be suppressed"""
    from opentelemetry import context as context_api
    from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY

    return context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is True
