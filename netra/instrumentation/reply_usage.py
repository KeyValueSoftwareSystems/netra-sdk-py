"""Keeps the tokens of a model reply on one span when an agent library and its provider's client are both traced.

Netra's backend adds up the tokens of all spans in a trace. An agent library reports the usage of a reply,
and so does the provider call that it made for the reply, if that call is traced. Whether it is can't be told
from the settings, so it is decided for each reply: the first span that has the tokens keeps them.

The agent instrumentation marks the context in which it calls the model with a :class:`ReplyUsage`.
``InstrumentationSpanProcessor`` reports the spans that start there, whichever instrumentation starts them.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from opentelemetry import context as context_api

from netra.config import get_active_config

_RUN_KEY = context_api.create_key("netra-run-usage")
_REPLY_KEY = context_api.create_key("netra-reply-usage")
_TOKEN_ATTRIBUTES = (
    "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.completion_tokens",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
)
_PROVIDER = object()


class ReplyUsage:
    """Who has the tokens of one reply: a provider span, or the span of the reply."""

    def __init__(self) -> None:
        # Before and after the call to the model, the application's own code can run in the marked context
        self.is_calling = False
        # ``setdefault`` is atomic, so the provider span and the reply can't both have the tokens,
        # also when they end on different threads
        self._owner: Dict[str, Any] = {}

    def claim_for_provider(self, span: Any) -> Any:
        """Return the span of the reply if it already has the tokens that the provider's ``span`` has, or None."""
        if not has_exported_tokens(span):
            return None
        owner = self._owner.setdefault("span", _PROVIDER)
        return None if owner is _PROVIDER else owner

    def claim_for_reply(self, reply_span: Any, has_tokens: bool) -> bool:
        """Return whether ``reply_span`` gets the tokens. A reply without any leaves them to the provider."""
        return has_tokens and self._owner.setdefault("span", reply_span) is reply_span


class RunUsage:
    """The reply that one agent run got last."""

    def __init__(self) -> None:
        self.reply: Optional[ReplyUsage] = None
        self.unfinished_stream: Any = None  # The library's object for a streamed reply that was not read to the end

    def claim(self, reply_span: Any, has_tokens: bool) -> bool:
        """Return whether ``reply_span`` gets the tokens of the last reply."""
        return self.reply is None or self.reply.claim_for_reply(reply_span, has_tokens)


def current_run_usage() -> Optional[RunUsage]:
    run: Optional[RunUsage] = context_api.get_value(_RUN_KEY)
    return run


def set_run_usage(run: RunUsage, context: context_api.Context) -> context_api.Context:
    """Return a context for an agent run, which may be part of another one."""
    return context_api.set_value(_REPLY_KEY, None, context_api.set_value(_RUN_KEY, run, context))


@contextmanager
def calling_model() -> Iterator[None]:
    """Mark the context in which an agent library prepares a request and calls the model."""
    token = context_api.attach(context_api.set_value(_REPLY_KEY, ReplyUsage()))
    try:
        yield
    finally:
        context_api.detach(token)


def preparing_request() -> None:
    """Tell that the run starts another request, which may get its reply without calling the model."""
    run = current_run_usage()
    if run is not None:
        run.reply = None


def request_prepared() -> None:
    """Tell that the spans that start in the marked context from now on are calls for the reply."""
    run = current_run_usage()
    reply: Any = context_api.get_value(_REPLY_KEY)
    if run is not None and reply is not None:
        reply.is_calling = True
        run.reply = reply


def model_called() -> None:
    """Tell that all calls for the reply were made. Work that the call started keeps the marked context."""
    reply: Any = context_api.get_value(_REPLY_KEY)
    if reply is not None:
        reply.is_calling = False


def reply_called_for() -> Optional[ReplyUsage]:
    """Return the reply that a span which starts now is a call for, or None. Runs for every span."""
    reply: Any = context_api.get_value(_REPLY_KEY)
    if reply is None or not reply.is_calling:
        return None
    return reply  # type: ignore[no-any-return]


def has_exported_tokens(span: Any) -> bool:
    """Return whether ``span`` has tokens that the backend will count, so not when its name is blocked."""
    attributes = span.attributes or {}
    if not any(attributes.get(name) not in (None, 0, "0") for name in _TOKEN_ATTRIBUTES):
        return False
    return not is_blocked_by_name(span)


def is_blocked_by_name(span: Any) -> bool:
    """Return whether ``blocked_spans`` or ``block_spans_local`` keeps ``span`` from being exported."""
    from netra.exporters.utils import PatternMatcher  # it imports the span processors, which import this module

    config = get_active_config()
    blocked = PatternMatcher((config.blocked_spans if config is not None else None) or [])
    return bool((span.attributes or {}).get("netra.local_blocked")) or blocked.matches(span.name)
