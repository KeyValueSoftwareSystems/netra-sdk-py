"""Repairs applied right after a traceloop instrumentation.

Some traceloop instrumentors patch a library in a way that changes how the
client's code behaves, not just what gets recorded.  A tracer must never do
that, so each repair here undoes the offending part of one instrumentor and
leaves the rest of its tracing in place.

The libraries being repaired are never imported here: this module is loaded
with the activation machinery, and importing them would defeat deferred
activation.  A repair only touches modules already in ``sys.modules``.
"""

import sys
from typing import Callable, Mapping

import wrapt

from netra.instrumentation.anthropic_usage import install as keep_anthropic_usage_with_messages
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_LANGCHAIN_MIDDLEWARE_MODULE = "langchain.agents.middleware.types"

# Every hook traceloop's LangChain instrumentor wraps on ``AgentMiddleware``.
_LANGCHAIN_MIDDLEWARE_HOOKS = (
    "before_agent",
    "before_model",
    "after_model",
    "after_agent",
    "abefore_agent",
    "abefore_model",
    "aafter_model",
    "aafter_agent",
)


def remove_langchain_middleware_hook_wrappers() -> None:
    """Undo traceloop's wrapping of the hooks on LangChain's ``AgentMiddleware``.

    ``create_agent`` adds a graph node for a middleware hook only when the
    middleware overrides it, which it tests with
    ``type(m).before_model is not AgentMiddleware.before_model``.  traceloop
    wraps those hooks on the base class with ``wrapt``, and every read of a
    wrapped method returns a new bound wrapper, so that test is true for every
    hook of every middleware.  Each middleware then contributes a node per hook
    whether it defines one or not: an agent graph of 6 nodes grows to 40, a
    model round costs about 20 graph steps instead of 2, and agents run into
    LangGraph's recursion limit after a tenth of the rounds they had before.

    The wrappers record nothing useful either: a middleware that defines a hook
    replaces the wrapped base method, so spans were only ever produced for the
    empty defaults.  The rest of traceloop's LangChain tracing (callbacks, graph
    invocations, ``create_agent``) is untouched.
    """
    module = sys.modules.get(_LANGCHAIN_MIDDLEWARE_MODULE)
    if module is None:
        # traceloop imports this module to wrap it, so if it is absent the
        # hooks were never wrapped.
        return

    middleware_class = getattr(module, "AgentMiddleware", None)
    if middleware_class is None:
        return

    for hook_name in _LANGCHAIN_MIDDLEWARE_HOOKS:
        # Read the class __dict__, not the attribute: reading a wrapt wrapper
        # through the class goes through its descriptor and yields a bound
        # wrapper, not the object that has to be replaced.
        # Only wrapt proxies are removed, so a decorator LangChain itself puts
        # on a hook is never stripped.
        attribute = vars(middleware_class).get(hook_name)
        if isinstance(attribute, wrapt.ObjectProxy):
            setattr(middleware_class, hook_name, attribute.__wrapped__)
            logger.debug("Removed traceloop wrapper from AgentMiddleware.%s", hook_name)


# Traceloop instrument name -> repair to run once that instrument is applied.
TRACELOOP_FIXUPS: Mapping[str, Callable[[], None]] = {
    "ANTHROPIC": keep_anthropic_usage_with_messages,
    "LANGCHAIN": remove_langchain_middleware_hook_wrappers,
}


def apply_traceloop_fixups(name: str) -> None:
    """Run the repair registered for the traceloop instrument *name*, if any.

    Args:
        name: Traceloop ``Instruments`` member name that was just applied.
    """
    fixup = TRACELOOP_FIXUPS.get(name)
    if fixup is not None:
        fixup()
