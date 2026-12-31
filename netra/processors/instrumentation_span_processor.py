"""Span processor for instrumentation name recording, attribute truncation, header redaction, and usage stripping."""

import os
from contextlib import suppress
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Set, Union

from opentelemetry import context as otel_context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from netra.config import Config, get_attribute_max_len
from netra.instrumentation.anthropic_usage import InstrumentedCall, current_call
from netra.instrumentation.http.headers import (
    REDACTED,
    get_sensitive_headers,
    is_sensitive_header,
    redact_header_value,
)
from netra.instrumentation.http.url import redact_query_secrets, redact_url_secrets
from netra.instrumentation.instruments import InstrumentSet, instrumentation_name_for_scope
from netra.instrumentation.reply_usage import ReplyUsage, has_exported_tokens, reply_called_for
from netra.netra_logger import get_logger
from netra.processors.utils import replace_span_attributes

logger = get_logger(__name__)

# Type aliases
TruncatableValue = Union[str, bytes, bytearray]
SetAttributeFunc = Callable[[str, Any], None]

# Constants
_HTTPX_INSTRUMENTATION = "httpx"
_URL_ATTRIBUTE_KEYS = frozenset({"http.url", "url.full"})
# Attributes holding a URL, or only its query string; the secrets in them are redacted on end.
_REDACTED_URL_ATTRIBUTE_KEYS = frozenset(
    {
        "http.url",
        "url.full",
        "http.target",
        "gen_ai.request.url",  # deepgram
        "gen_ai.request.callback",  # deepgram, elevenlabs
        "gen_ai.request.file_type",  # elevenlabs puts the cloud storage URL here
    }
)
_REDACTED_QUERY_ATTRIBUTE_KEYS = frozenset({"url.query"})
_DEFAULT_BLOCKED_URL_PATTERNS = frozenset({"getnetra", "githubusercontent"})

# Usage attributes core prices a span from.  Spans from a cost-excluded
# instrumentation lose all of them, so the call is priced only from the span
# the user reports it on (for example, in their proxy layer).
_CUSTOM_USAGE_ATTRIBUTE = f"{Config.LIBRARY_NAME}.usage"
_AUDIO_DURATION_ATTRIBUTE = "gen_ai.audio.duration"
# Prefixes rather than a key list: every instrumentation writes usage under
# different keys, and core reads both cache spellings and the per-TTL counts.
_USAGE_ATTRIBUTE_PREFIXES = ("gen_ai.usage.", "llm.usage.")


def _is_usage_attribute(key: str) -> bool:
    """Return whether ``key`` carries usage core can price from.

    ``netra.usage`` is matched exactly, so ``netra.usage.source`` (not priced) is kept.
    """
    return key in (_CUSTOM_USAGE_ATTRIBUTE, _AUDIO_DURATION_ATTRIBUTE) or key.startswith(_USAGE_ATTRIBUTE_PREFIXES)


# ``anthropic`` >=1.14.0 makes its own span for each call. Clients of cloud platforms add the platform to the
# scope (``com.anthropic.sdk.python.bedrock``).
_ANTHROPIC_LIBRARY_SCOPE = "com.anthropic.sdk.python"
_ANTHROPIC_INSTRUMENTATION_SCOPE = "opentelemetry.instrumentation.anthropic"
_RESPONSE_ID_ATTRIBUTE = "gen_ai.response.id"
# The library's name for the tokens written to the prompt cache, and the one core reads.
_CACHE_WRITE_ATTRIBUTE = "gen_ai.usage.cache_write.input_tokens"
_CACHE_CREATION_ATTRIBUTE = "gen_ai.usage.cache_creation.input_tokens"
_TOTAL_TOKENS_ATTRIBUTE = "gen_ai.usage.total_tokens"
_TOKENS_ATTRIBUTES = ("gen_ai.usage.prompt_tokens", "gen_ai.usage.completion_tokens")
# The two spans of a call end right after each other, so only the latest calls matter.
_MAX_COUNTED = 4096


def _is_anthropic_library_span(span: ReadableSpan) -> bool:
    """Return whether the ``anthropic`` library itself made ``span``.

    Its scope is deliberately not in ``THIRD_PARTY_INSTRUMENTATION_SCOPES``: ``root_instruments`` would then drop
    root spans of the library, also when it has the only tokens because ``block_instruments`` has Anthropic.
    """
    scope_name = getattr(getattr(span, "instrumentation_scope", None), "name", None)
    return isinstance(scope_name, str) and f"{scope_name}.".startswith(f"{_ANTHROPIC_LIBRARY_SCOPE}.")


# The semantic-convention prefixes upstream OTel instrumentations record headers
# under (``opentelemetry.util.http.normalise_{request,response}_header_name``).
_HEADER_ATTRIBUTE_PREFIXES = ("http.request.header.", "http.response.header.")


def _header_name(key: str) -> Optional[str]:
    """Return the header part of a header attribute key, or ``None`` for any other key."""
    for prefix in _HEADER_ATTRIBUTE_PREFIXES:
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return None


def _redact_text(value: Any, redact: Callable[[str], str]) -> Any:
    """Apply *redact* to a string attribute value, or to each item of a sequence value."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, bytes):
        # latin-1 maps every byte to one character and back, so other bytes are unchanged.
        return redact(value.decode("latin-1")).encode("latin-1")
    if isinstance(value, (list, tuple)):
        return tuple(_redact_text(item, redact) for item in value)
    return value


def _redact_attribute(key: str, value: Any, sensitive_headers: FrozenSet[str]) -> Any:
    """Return *value* with credentials removed; an equal value when there is nothing to redact."""
    header = _header_name(key)
    if header is not None:
        if is_sensitive_header(header, sensitive_headers):
            return (REDACTED,)
        return _redact_text(value, lambda text: redact_header_value(header, text, sensitive_headers))
    if key in _REDACTED_URL_ATTRIBUTE_KEYS:
        return _redact_text(value, redact_url_secrets)
    if key in _REDACTED_QUERY_ATTRIBUTE_KEYS:
        return _redact_text(value, redact_query_secrets)
    return value


def _load_blocked_url_patterns() -> frozenset[str]:
    """Loads blocked URL patterns from defaults plus optional env var additions.

    Environment variable format:
        BLOCKED_URL_PATTERNS="pattern1,pattern2,pattern3"
    """
    try:
        patterns = set(_DEFAULT_BLOCKED_URL_PATTERNS)
        env_patterns = os.getenv("BLOCKED_URL_PATTERNS", "")

        for pattern in env_patterns.split(","):
            normalized_pattern = pattern.strip().lower()
            if normalized_pattern:
                patterns.add(normalized_pattern)

        return frozenset(patterns)
    except Exception as e:
        logger.warning(f"Failed to load blocked URL patterns: {e}")
        return _DEFAULT_BLOCKED_URL_PATTERNS


_BLOCKED_URL_PATTERNS: Optional[frozenset[str]] = None


def _get_blocked_url_patterns() -> frozenset[str]:
    """Returns the blocked URL patterns, loading them lazily on first access.

    This defers reading the BLOCKED_URL_PATTERNS env var until runtime so that
    callers such as ``load_dotenv()`` or ``Netra.init()`` have a chance to
    populate the environment before the patterns are resolved.
    """
    global _BLOCKED_URL_PATTERNS
    if _BLOCKED_URL_PATTERNS is None:
        _BLOCKED_URL_PATTERNS = _load_blocked_url_patterns()
    return _BLOCKED_URL_PATTERNS


# Pre-computed allowed instrumentation names (excludes the ALL sentinel)
_ALLOWED_INSTRUMENTATION_NAMES: Set[str] = {member.value for member in InstrumentSet if member is not InstrumentSet.ALL}


class InstrumentationSpanProcessor(SpanProcessor):  # type: ignore[misc]
    """Span processor that records instrumentation names and truncates attribute values.
    The processor also marks spans as locally blocked when HTTP URLs match certain
    patterns (e.g., internal service URLs).
    """

    def __init__(self, cost_excluded_instrument_names: FrozenSet[str] = frozenset()) -> None:
        """Snapshot the sensitive header set once; the active config is fixed by the time processors are built.

        Args:
            cost_excluded_instrument_names: Instrumentation names (``InstrumentSet``
                values) whose spans have their usage attributes removed before
                export.  Empty by default, which removes nothing.
        """
        self._sensitive_headers = get_sensitive_headers()
        self._cost_excluded_instrument_names = cost_excluded_instrument_names
        # The span ids and response ids of what is counted on a span of the ``anthropic`` library, oldest first
        self._counted: Dict[Union[int, str], bool] = {}

    def on_start(
        self,
        span: Span,
        parent_context: Optional[otel_context.Context] = None,
    ) -> None:
        """Called when a span is started.

        Wraps the span's `set_attribute` method to enable value truncation,
        truncates any pre-existing attributes (those passed at span creation
        time bypass the wrapper since they are written in ``__init__`` before
        ``on_start`` fires), and sets the instrumentation name attribute if
        applicable.

        Args:
            span: The span that was started.
            parent_context: The parent context of the span, if any.
        """
        try:
            self._wrap_set_attribute(span)
            self._truncate_existing_attributes(span)
            self._set_instrumentation_name_attribute(span)
            self._follow_anthropic_call(span)
            reply = reply_called_for()
            # An excluded provider's usage is removed anyway, so the span of the reply keeps the tokens
            if reply is not None and not self._is_cost_excluded(span):
                self._keep_tokens_of_reply_once(span, reply)
        except Exception:
            logger.exception("Error in on_start processing")

    def on_end(self, span: ReadableSpan) -> None:
        """Redact sensitive ``http.{request,response}.header.*`` attributes recorded by
        upstream OTel instrumentations, replacing their values with ``[REDACTED]``,
        redact secrets in URL attributes, and remove the usage attributes of spans from cost-excluded instrumentations
        and of spans whose call is counted on another span.

        Must run before the exporting span processor: every processor's ``on_end``
        receives the same span, so replacing its attributes here (``replace_span_attributes``;
        OTel >=1.43 makes them immutable by now) is what the exporter sees.
        This processor is registered well before the exporter (see ``tracer.py``).
        Stripping usage here rather than at write time also covers attributes passed at
        span creation and the token aliases ``SpanIOProcessor`` writes after this
        processor's ``set_attribute`` wrapper.

        Args:
            span: The ended span.
        """
        try:
            attributes = getattr(span, "_attributes", None)
            if not attributes:
                return
            old_attributes = dict(attributes)
        except Exception:
            logger.exception("Error reading attributes of ended span")
            return
        new_attributes = dict(old_attributes)
        # One attribute at a time, so a failure on one can't stop the others being redacted.
        for key, value in old_attributes.items():
            try:
                new_attributes[key] = _redact_attribute(key, value, self._sensitive_headers)
            except Exception:
                logger.exception("Error redacting attribute '%s' on span", key)
                new_attributes[key] = REDACTED

        # Separate from redaction so a failure here can't stop the redacted attributes being applied.
        try:
            new_attributes = self._settle_usage(span, new_attributes)
        except Exception:
            logger.exception("Error settling the usage attributes of ended span")

        if new_attributes == old_attributes:
            return
        try:
            replace_span_attributes(span, new_attributes)
        except Exception:
            logger.exception("Error replacing attributes on ended span")

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Forces export of all spans. No-op for this processor.

        Args:
            timeout_millis: Maximum time to wait for flush completion.

        Returns:
            True, indicating success (no-op).
        """
        return True

    def shutdown(self) -> None:
        """Shuts down the processor. No-op for this processor."""

    def _keep_tokens_of_reply_once(self, span: Span, reply: ReplyUsage) -> None:
        """Remove the usage of a provider call when it ends, if the span of the model's reply already has it.

        This happens before ``on_end``, which gets a copy of the span.

        Args:
            span: The span of the provider call.
            reply: The reply the call was made for.
        """

        def end(end_time: Optional[int] = None) -> None:
            try:
                reply_span = reply.claim_for_provider(span) if span.is_recording() else None
                if reply_span is not None and not self._is_cost_excluded(reply_span):
                    kept = {key: value for key, value in span.attributes.items() if not _is_usage_attribute(key)}
                    replace_span_attributes(span, kept)
            except Exception:
                logger.debug("Failed to compare the usage of a provider call with its reply", exc_info=True)
            type(span).end(span, end_time)

        setattr(span, "end", end)

    @staticmethod
    def _follow_anthropic_call(span: Span) -> None:
        """Tell the running code of the Anthropic instrumentation, if any, which spans it has for its call."""
        call = current_call()
        if call is None:
            return
        if _is_anthropic_library_span(span):
            call.add_library_span(span)
        elif getattr(span.instrumentation_scope, "name", None) == _ANTHROPIC_INSTRUMENTATION_SCOPE:
            call.add_span(span)

    def _settle_usage(self, span: ReadableSpan, attributes: Dict[str, Any]) -> Dict[str, Any]:
        """Return *attributes* with the usage that the backend should count for ``span``.

        The ``anthropic`` library and an instrumentation can both have a span for one call. The library's ends
        first, and gives its usage to the span with the messages when that is certain to be exported
        (``netra.instrumentation.anthropic_usage``). Otherwise it keeps the usage, and the other span loses its own.
        A library's span without usage changes nothing.

        Args:
            span: The ended span.
            attributes: Its attributes.
        """
        usage = {key: value for key, value in attributes.items() if _is_usage_attribute(key)}
        others = {key: value for key, value in attributes.items() if key not in usage}
        if self._is_cost_excluded(span):
            return others

        call = current_call()
        if not _is_anthropic_library_span(span):
            handed_over = call.take_usage(span) if call is not None else None
            if handed_over is not None:
                return {**others, **handed_over}
            return others if self._is_counted_elsewhere(span, call) else attributes

        if _CACHE_WRITE_ATTRIBUTE in usage:
            usage.setdefault(_CACHE_CREATION_ATTRIBUTE, usage[_CACHE_WRITE_ATTRIBUTE])
        tokens = sum(usage.get(key) or 0 for key in _TOKENS_ATTRIBUTES)
        if tokens and call is not None and call.hand_over(span, {**usage, _TOTAL_TOKENS_ATTRIBUTE: tokens}):
            return others
        if has_exported_tokens(span):
            self._remember_counted(span.context.span_id)
            if call is None or call.span is None:
                self._remember_counted(attributes.get(_RESPONSE_ID_ATTRIBUTE))
        return {**others, **usage}

    def _is_counted_elsewhere(self, span: ReadableSpan, call: Optional[InstrumentedCall]) -> bool:
        """Return whether a span of the ``anthropic`` library, or one that got its usage, has the tokens of ``span``.

        Args:
            span: The ended span, which is not one of the library.
            call: The running code of the Anthropic instrumentation, if any.
        """
        scope_name = getattr(getattr(span, "instrumentation_scope", None), "name", None)
        if not isinstance(scope_name, str) or instrumentation_name_for_scope(scope_name) is None:
            return False  # The application's own spans are left alone
        if call is not None and call.span is not None and scope_name == _ANTHROPIC_INSTRUMENTATION_SCOPE:
            return call.usage is not None or call.library_span_id in self._counted
        # Another instrumentation, such as LangChain's, is only known to have the same response. The id is used up,
        # because a gateway that replays a reply repeats it
        response_id = (span.attributes or {}).get(_RESPONSE_ID_ATTRIBUTE)
        return isinstance(response_id, str) and self._counted.pop(response_id, False)

    def _remember_counted(self, key: Any) -> None:
        """Remember a span of the library, or a response, whose tokens are counted on the library's span."""
        if not key:
            return
        self._counted.pop(key, None)
        self._counted[key] = True
        while len(self._counted) > _MAX_COUNTED:
            # Another thread can change the dict at any step
            with suppress(StopIteration, RuntimeError, KeyError):
                del self._counted[next(iter(self._counted))]

    def _is_cost_excluded(self, span: ReadableSpan) -> bool:
        """Return whether ``span`` comes from a cost-excluded instrumentation.

        Args:
            span: The span, started or ended.
        """
        if not self._cost_excluded_instrument_names:
            return False
        # Resolve without _extract_instrumentation_name's raw-name fallback: decorator and
        # Netra.start_span tracers are named by the user (func.__name__, module_name), so a
        # scope like "litellm" or "openai" must not be mistaken for that instrumentation.
        scope_name = getattr(getattr(span, "instrumentation_scope", None), "name", None)
        if not isinstance(scope_name, str):
            return False
        if _is_anthropic_library_span(span):
            return InstrumentSet.ANTHROPIC.value in self._cost_excluded_instrument_names
        return instrumentation_name_for_scope(scope_name) in self._cost_excluded_instrument_names

    def _wrap_set_attribute(self, span: Span) -> None:
        """Wraps span.set_attribute and span.set_attributes to add truncation and URL blocking logic.

        ``set_attributes`` (plural) in the OTel SDK writes directly to
        ``_attributes`` without calling ``set_attribute``, so it must also be
        wrapped to ensure every value passes through truncation.

        The final write uses the **class method** ``type(span).set_attributes``
        rather than the captured ``span.set_attribute`` because in some OTel SDK
        versions ``set_attribute`` is implemented as
        ``self.set_attributes({key: value})``.  If our instance-level
        ``set_attributes`` wrapper were resolved via ``self``, the call chain
        ``set_attribute → self.set_attributes → wrapper → set_attribute → …``
        would recurse infinitely.  Calling the class method directly bypasses
        the instance attribute and breaks the cycle.

        Args:
            span: The span whose set_attribute/set_attributes methods will be wrapped.
        """
        _cls_set_attributes = type(span).set_attributes
        self._extract_instrumentation_name(span)

        def _write_attribute(key: str, value: Any) -> None:
            """Terminal write that calls the class method directly."""
            _cls_set_attributes(span, {key: value})

        self._check_and_mark_blocked_url(span, _write_attribute)

        def wrapped_set_attribute(key: str, value: Any) -> None:
            self._handle_set_attribute(
                key=key,
                value=value,
                original_set_attribute=_write_attribute,
            )

        def wrapped_set_attributes(attributes: Mapping[str, Any]) -> None:
            if not attributes:
                return
            truncated_attrs: dict[str, Any] = {}
            for key, value in attributes.items():
                try:
                    if key in _URL_ATTRIBUTE_KEYS:
                        self._mark_blocked_if_internal_url(_write_attribute, value)
                    truncated_attrs[key] = self._truncate_value(value)
                except Exception:
                    truncated_attrs[key] = value
            _cls_set_attributes(span, truncated_attrs)

        setattr(span, "set_attribute", wrapped_set_attribute)
        setattr(span, "set_attributes", wrapped_set_attributes)

    def _truncate_existing_attributes(self, span: Span) -> None:
        """Truncate attributes that were passed at span creation time.

        Attributes supplied via ``tracer.start_span(attributes={...})`` are
        written to ``span._attributes`` in the Span constructor before
        ``on_start`` fires, so they bypass the ``set_attribute`` wrapper.
        This method retroactively applies truncation to those values.

        Args:
            span: The span whose pre-existing attributes should be truncated.
        """
        attrs = getattr(span, "_attributes", None)
        if not attrs or not hasattr(attrs, "__setitem__"):
            return

        for key in list(attrs.keys()):
            value = attrs[key]
            truncated = self._truncate_value(value)
            if truncated is not value:
                attrs[key] = truncated

    def _handle_set_attribute(
        self,
        key: str,
        value: Any,
        original_set_attribute: SetAttributeFunc,
    ) -> None:
        """Handles a set_attribute call with truncation and URL blocking.

        Args:
            key: The attribute key.
            value: The attribute value.
            original_set_attribute: The original set_attribute function.
            is_httpx: Whether this is an HTTPX instrumentation span.
        """
        try:
            if key in _URL_ATTRIBUTE_KEYS:
                self._mark_blocked_if_internal_url(original_set_attribute, value)

            truncated_value = self._truncate_value(value)
            original_set_attribute(key, truncated_value)
        except Exception:
            self._fallback_set_attribute(original_set_attribute, key, value)

    @staticmethod
    def _fallback_set_attribute(
        original_set_attribute: SetAttributeFunc,
        key: str,
        value: Any,
    ) -> None:
        """Attempts to set attribute without truncation as a fallback.

        Args:
            original_set_attribute: The original set_attribute function.
            key: The attribute key.
            value: The attribute value.
        """
        try:
            original_set_attribute(key, value)
        except Exception:
            pass

    def _set_instrumentation_name_attribute(self, span: Span) -> None:
        """Sets the instrumentation name attribute on the span if allowed.

        Args:
            span: The span to set the attribute on.
        """
        instrumentation_name = self._extract_instrumentation_name(span)
        if instrumentation_name in _ALLOWED_INSTRUMENTATION_NAMES:
            attribute_key = f"{Config.LIBRARY_NAME}.instrumentation.name"
            span.set_attribute(attribute_key, instrumentation_name)

    @staticmethod
    def _extract_instrumentation_name(span: ReadableSpan) -> Optional[str]:
        """Extracts the instrumentation name from the span's scope.

        An instrumentation scope resolves to its ``InstrumentSet`` value through
        ``instrumentation_name_for_scope`` (``netra.instrumentation.mistralai``
        to ``mistral_ai``, ``livekit-agents`` to ``livekit``).  Any other scope
        is returned unchanged.

        Args:
            span: The span to extract the instrumentation name from.

        Returns:
            The instrumentation name, or None if not available.
        """
        scope = getattr(span, "instrumentation_scope", None)
        if scope is None:
            return None

        name = getattr(scope, "name", None)
        if not isinstance(name, str) or not name:
            return None

        return instrumentation_name_for_scope(name) or name

    @staticmethod
    def _is_httpx_instrumentation(instrumentation_name: Optional[str]) -> bool:
        """Checks if the instrumentation name indicates HTTPX.

        Args:
            instrumentation_name: The instrumentation name to check.

        Returns:
            True if this is HTTPX instrumentation, False otherwise.
        """
        if not instrumentation_name:
            return False
        return instrumentation_name.lower() == _HTTPX_INSTRUMENTATION

    def _check_and_mark_blocked_url(
        self,
        span: Span,
        original_set_attribute: SetAttributeFunc,
    ) -> None:
        """Checks existing URL attributes and marks span if URL is internal.

        Args:
            span: The span to check.
            original_set_attribute: The original set_attribute function.
        """
        for url_key in _URL_ATTRIBUTE_KEYS:
            url = self._get_span_attribute(span, url_key)
            if url is not None:
                self._mark_blocked_if_internal_url(original_set_attribute, url)
                return

    @staticmethod
    def _mark_blocked_if_internal_url(
        original_set_attribute: SetAttributeFunc,
        url: Any,
    ) -> None:
        """Marks the span as locally blocked if URL matches internal patterns.

        Args:
            original_set_attribute: The original set_attribute function.
            url: The URL to check.
        """
        if not isinstance(url, str):
            return

        url_lower = url.lower()
        for pattern in _get_blocked_url_patterns():
            if pattern in url_lower:
                original_set_attribute("netra.local_blocked", True)
                return

    @staticmethod
    def _get_span_attribute(span: Span, key: str) -> Any:
        """Retrieves an attribute value from a span.

        Attempts to access attributes through both public and private interfaces
        for compatibility with different span implementations.

        Args:
            span: The span to get the attribute from.
            key: The attribute key.

        Returns:
            The attribute value, or None if not found.
        """
        for attr_name in ("attributes", "_attributes"):
            try:
                attrs = getattr(span, attr_name, None)
                if attrs is not None and hasattr(attrs, "get"):
                    value = attrs.get(key)
                    if value is not None:
                        return value
            except Exception:
                continue
        return None

    def _truncate_value(self, value: Any) -> Any:
        """Truncates string/bytes values to the configured maximum length.

        Handles nested structures (lists and dicts) by truncating string/bytes
        values within them.

        Args:
            value: The value to truncate.

        Returns:
            The truncated value, or the original value if truncation fails.
        """
        try:
            return self._do_truncate(value)
        except Exception:
            return value

    def _do_truncate(self, value: Any) -> Any:
        """Performs the actual truncation logic.

        Args:
            value: The value to truncate.

        Returns:
            The truncated value.
        """
        max_len = get_attribute_max_len()

        if isinstance(value, str):
            return value[:max_len] if len(value) > max_len else value

        if isinstance(value, (bytes, bytearray)):
            return value[:max_len] if len(value) > max_len else value

        if isinstance(value, list):
            return self._truncate_list(value)

        if isinstance(value, dict):
            return self._truncate_dict(value)

        return value

    def _truncate_list(self, items: list[Any]) -> list[Any]:
        """Truncates truncatable values within a list.

        Args:
            items: The list to process.

        Returns:
            A new list with truncated values.
        """
        return [self._do_truncate(item) if isinstance(item, (str, bytes, bytearray)) else item for item in items]

    def _truncate_dict(self, mapping: dict[str, Any]) -> dict[str, Any]:
        """Truncates truncatable values within a dict.

        Args:
            mapping: The dict to process.

        Returns:
            A new dict with truncated values.
        """
        return {
            key: self._do_truncate(val) if isinstance(val, (str, bytes, bytearray)) else val
            for key, val in mapping.items()
        }
