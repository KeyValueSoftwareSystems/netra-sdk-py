import json
import math
import re
from typing import Any, Callable, Dict, Optional, Union

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor

from netra.netra_logger import get_logger

logger = get_logger(__name__)


class _JsonTooDeepError(Exception):
    """Raised when JSON is nested deeper than the scrubber walks."""


class ScrubbingSpanProcessor(SpanProcessor):  # type: ignore[misc]
    """OpenTelemetry span processor that scrubs sensitive data from span attributes using pydantic logfire patterns."""

    # Common patterns for sensitive data detection (based on pydantic logfire scrubbing)
    SENSITIVE_PATTERNS = {
        # API keys first to avoid other patterns interfering
        "api_key": re.compile(
            r"(?:Token:\s*\S{32,})"  # scrub entire "Token: <value>" where value is 32+ non-space
            r"|(?:sk-[A-Za-z0-9]{16,})"  # scrub only the sk-... token (keep labels like "API Key:")
        ),
        "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", re.IGNORECASE),
        "phone": re.compile(r"(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}"),
        # Run credit card BEFORE SSN to avoid SSN partially matching inside card numbers
        "credit_card": re.compile(r"(?<!\d)(?:4\d{15}|5[1-5]\d{14}|3[47]\d{13}|6(?:011|5\d{2})\d{12})(?!\d)"),
        "ssn": re.compile(r"\b\d{3}-?\d{2}-?\d{4}\b"),
        "password": re.compile(r"(?i)(?:password|passwd|pwd|secret|token)\s*[:=]\s*\S+"),
        "bearer_token": re.compile(r"(?i)(?:authorization:\s*)?bearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "authorization": re.compile(r"(?i)authorization\s*:\s*\S+"),
    }

    # Sensitive attribute keys that should be scrubbed
    SENSITIVE_KEYS = {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "key",
        "api_key",
        "auth",
        "authorization",
        "bearer",
        "credential",
        "private_key",
        "access_token",
        "refresh_token",
        "session_token",
        "x-api-key",
        "x-auth-token",
        "cookie",
        "set-cookie",
    }

    # Attributes holding JSON message lists; their strings are scrubbed one by one so the JSON stays valid.
    JSON_ATTRIBUTES = {"input", "output"}

    # Usage and cost entries, and the fields whose numbers are kept: a long cost looks like a card or phone number.
    USAGE_ATTRIBUTE = "netra.usage"
    USAGE_NUMBER_FIELDS = ("units_used", "cost_in_usd")

    # JSON nested deeper than this, counting JSON inside JSON strings, is scrubbed as plain text.
    MAX_JSON_DEPTH = 100
    JSON_CONTAINER_START = re.compile(r"\s*[\[{]")

    # Words that make a key inside JSON (tool arguments, message fields) sensitive.
    SENSITIVE_JSON_KEY_WORDS = {
        "password",
        "passwd",
        "pwd",
        "secret",
        "secrets",
        "credential",
        "credentials",
        "cookie",
        "authorization",
        "bearer",
    }
    # Keys sensitive only as a whole, so that e.g. ``author`` or ``max_tokens`` are kept.
    SENSITIVE_JSON_KEYS = {"auth", "apikey", "token"}
    # ``<qualifier>_key`` / ``<qualifier>_token``, e.g. ``api_key``, ``accessToken``, but not ``keyword`` or ``sort_key``.
    SENSITIVE_KEY_QUALIFIERS = {
        "api",
        "private",
        "secret",
        "access",
        "refresh",
        "session",
        "id",
        "auth",
        "client",
        "encryption",
        "signing",
    }

    # Last dotted part of an attribute key that holds a token count or limit, once snake-cased: ``max_tokens``,
    # ``input_token_count``, ``cache_creation_input_tokens_30m``, but not ``github_token``.
    TOKEN_COUNT_NAME = re.compile(r"(?:^|_)(?:tokens|token_(?:count|limit|budget))(?:_|$)")
    # OpenInference's names, which put the count's kind last.
    OPENINFERENCE_TOKEN_COUNT = re.compile(
        r"llm\.token_count\.(?:prompt|completion|total)(?:_details\.(?:audio|reasoning|cache_(?:read|write|input)))?"
    )
    # A count recorded as text, as Deepgram usage is.
    TOKEN_COUNT_TEXT = re.compile(r"[0-9]{1,12}(?:\.0)?")
    # Numbers from here up are as long as a card number, so they are not taken for a count.
    TOKEN_COUNT_LIMIT = 10**12

    TOKEN_TIMING_NAME = re.compile(r"(?:^|_)time_(?:to_first|per_output)_token$")
    # A duration as ``str(float)`` writes it: always with a fraction or an exponent, unlike a digit-only secret.
    TOKEN_TIMING_TEXT = re.compile(r"[0-9]{1,5}\.[0-9]{1,20}(?:e-[0-9]{1,3})?|[0-9]e-[0-9]{1,3}")
    TOKEN_TIMING_LIMIT_SECONDS = 24 * 60 * 60

    # Words that make ``<word>_tokens`` a credential (``time`` is for ``one_time_tokens``).
    # Separate because that set also decides which keys inside JSON are scrubbed.
    CREDENTIAL_TOKEN_QUALIFIERS = SENSITIVE_KEY_QUALIFIERS | {
        "otp",
        "mfa",
        "pin",
        "time",
        "verification",
        "reset",
        "csrf",
        "xsrf",
        "jwt",
        "device",
        "bot",
        "github",
        "slack",
    }

    def __init__(self):  # type: ignore[no-untyped-def]
        """Initialize the scrubbing span processor."""
        self.scrub_replacement = "[SCRUBBED]"

    def on_start(self, span: trace.Span, parent_context: Optional[otel_context.Context] = None) -> None:
        """
        Start span and wrap set_attribute.

        Args:
            span: The span to start.
            parent_context: The parent context of the span.
        """
        return

    def on_end(self, span: trace.Span) -> None:
        """
        Scrub sensitive data from span attributes when span ends.

        Args:
            span: The span to end.
        """
        try:
            # Get span attributes
            if hasattr(span, "_attributes") and span._attributes:
                scrubbed_attributes = {}
                for key, value in span._attributes.items():
                    try:
                        scrubbed_key, scrubbed_value = self._scrub_key_value(key, value)
                    except Exception:
                        # Fail closed: a value that can't be scrubbed is never exported as it was.
                        logger.exception(f"Error scrubbing span attribute {key!r}")
                        scrubbed_key, scrubbed_value = key, self.scrub_replacement
                    scrubbed_attributes[scrubbed_key] = scrubbed_value

                # Replace the attributes with scrubbed versions
                span._attributes = scrubbed_attributes

        except Exception as e:
            logger.exception(f"Error scrubbing span attributes: {e}")
            return

    def _scrub_key_value(self, key: str, value: Any) -> tuple[str, Any]:
        """Scrub sensitive data from a key-value pair.

        Args:
            key: The attribute key
            value: The attribute value

        Returns:
            Tuple of (scrubbed_key, scrubbed_value)
        """
        # A sensitive key hides everything but token counts; the values of a dict are judged by their own keys.
        if self._is_sensitive_key(key) and not isinstance(value, dict):
            is_measurement = self._get_measurement_check(key)
            if isinstance(value, (list, tuple)):
                return key, self._scrub_sensitive_list(value, is_measurement)
            return key, value if is_measurement and is_measurement(value) else self.scrub_replacement

        # Scrub value based on its type
        if isinstance(value, str) and key in self.JSON_ATTRIBUTES:
            return key, self._scrub_json_string(value)
        if isinstance(value, str) and key == self.USAGE_ATTRIBUTE:
            return key, self._scrub_usage(value)
        if isinstance(value, str):
            scrubbed_value = self._scrub_string_value(value)
            return key, scrubbed_value
        elif isinstance(value, dict):
            return key, self._scrub_dict_value(value)
        elif isinstance(value, (list, tuple)):
            return key, self._scrub_list_value(value)

        return key, value

    def _is_sensitive_key(self, key: str) -> bool:
        """Check if a key is considered sensitive.

        Args:
            key: The key to check

        Returns:
            True if the key is sensitive, False otherwise
        """
        key_lower = key.lower()
        return any(sensitive_key in key_lower for sensitive_key in self.SENSITIVE_KEYS)

    def _get_measurement_check(self, key: str) -> Optional[Callable[[Any], bool]]:
        """Return the check a value must pass to be exported although the key contains ``token``.

        Both the name and the value have to look like a token count, limit or timing, so a secret string under
        a count-like name is still scrubbed, and so is a number under a credential name (``access_tokens``,
        ``tokens.api_key``).

        Args:
            key: The attribute key

        Returns:
            The check for the values of a count or timing name, or None when the name is a credential's
        """
        name = self._to_snake_case(key.rsplit(".", 1)[-1])
        is_measurement: Callable[[Any], bool]
        if self.TOKEN_TIMING_NAME.search(name):
            is_measurement = self._is_duration
        elif self.TOKEN_COUNT_NAME.search(name) or self.OPENINFERENCE_TOKEN_COUNT.fullmatch(key):
            is_measurement = self._is_count
        else:
            return None
        words = self._to_snake_case(key).split("_")
        if any(
            prev in self.CREDENTIAL_TOKEN_QUALIFIERS and word in ("token", "tokens")
            for prev, word in zip(words, words[1:])
        ):
            return None
        # Nothing but the word "token" may make the name sensitive.
        return None if self._is_sensitive_key(re.sub(r"tokens?", " ", key.lower())) else is_measurement

    def _is_count(self, value: Any) -> bool:
        """Check whether a value is a number, or whole-number text, too short to be a card number."""
        if isinstance(value, str):
            return self.TOKEN_COUNT_TEXT.fullmatch(value) is not None
        return self._is_finite_number(value) and abs(value) < self.TOKEN_COUNT_LIMIT

    def _is_duration(self, value: Any) -> bool:
        """Check whether a value is a number of seconds under a day, or the text of a float that is."""
        if isinstance(value, str):
            if not self.TOKEN_TIMING_TEXT.fullmatch(value):
                return False
            value = float(value)
        return self._is_finite_number(value) and 0 <= value < self.TOKEN_TIMING_LIMIT_SECONDS

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        """Check whether a value is an int or a finite float, and not a bool."""
        if isinstance(value, float):
            return math.isfinite(value)
        return isinstance(value, int) and not isinstance(value, bool)

    def _scrub_string_value(self, value: str) -> str:
        """Scrub sensitive patterns from a string value.

        Args:
            value: The string value to scrub

        Returns:
            The scrubbed string value
        """
        scrubbed_value = value

        # Early catch-all for contiguous 13-19 digit sequences (credit/debit cards)
        scrubbed_value = re.sub(r"(?<!\d)\d{13,19}(?!\d)", self.scrub_replacement, scrubbed_value)

        for pattern_name, pattern in self.SENSITIVE_PATTERNS.items():
            if pattern.search(scrubbed_value):
                scrubbed_value = pattern.sub(self.scrub_replacement, scrubbed_value)

        # No extra fallback required now that we pre-scrub 13-19 digit sequences

        return scrubbed_value

    def _scrub_usage(self, value: str) -> str:
        """Scrub the ``netra.usage`` JSON list, keeping the units and cost of each entry.

        The result is valid JSON whenever the value was, because the backend ignores every entry otherwise.

        Args:
            value: The attribute value

        Returns:
            The scrubbed JSON, or the value scrubbed as text when it is not JSON
        """

        def parse_float(text: str) -> Union[float, str]:
            # ``NaN`` and ``Infinity`` can't be written back as valid JSON.
            number = float(text)
            return number if math.isfinite(number) else self.scrub_replacement

        try:
            usage = json.loads(value, parse_float=parse_float, parse_constant=parse_float)
            scrubbed = self._scrub_json_values(usage, 1)
        except ValueError:
            return self._scrub_string_value(value)
        except (_JsonTooDeepError, RecursionError):
            return json.dumps(self.scrub_replacement)
        if isinstance(usage, list):
            for entry, scrubbed_entry in zip(usage, scrubbed):
                if isinstance(entry, dict):
                    numbers = {name: entry[name] for name in self.USAGE_NUMBER_FIELDS if name in entry}
                    scrubbed_entry.update({k: v for k, v in numbers.items() if self._is_finite_number(v)})
        # Always written again: the original text can hold values that parsing drops, such as those of a repeated key.
        return json.dumps(scrubbed)

    def _scrub_json_string(self, value: str, depth: int = 0) -> str:
        """Scrub the values inside a JSON value so it stays valid JSON; non-JSON text is scrubbed as a string.

        Values and keys are scrubbed for patterns, as any other string is, and the value of a key naming a
        credential (see :meth:`_is_sensitive_json_key`) is replaced. A string inside the JSON that holds a JSON
        object or array, such as tool-call arguments, is scrubbed the same way. JSON nested too deep to walk is
        scrubbed as a string.

        Args:
            value: The attribute value
            depth: How deep in enclosing JSON the value sits

        Returns:
            The scrubbed value, unchanged when nothing was scrubbed
        """
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return self._scrub_string_value(value)
        try:
            scrubbed = self._scrub_json_values(parsed, depth + 1)
        except (_JsonTooDeepError, RecursionError):
            return self._scrub_string_value(value)
        return value if scrubbed == parsed else json.dumps(scrubbed, ensure_ascii=False)

    def _scrub_json_values(self, value: Any, depth: int) -> Any:
        """Recursively scrub sensitive patterns from the keys, strings and numbers of parsed JSON.

        Args:
            value: The parsed JSON value
            depth: How deep in the JSON the value sits

        Returns:
            The value with every matching key, string or number replaced

        Raises:
            _JsonTooDeepError: When the JSON is nested deeper than ``MAX_JSON_DEPTH``.
        """
        if depth > self.MAX_JSON_DEPTH:
            raise _JsonTooDeepError()
        if isinstance(value, str):
            if self.JSON_CONTAINER_START.match(value):
                return self._scrub_json_string(value, depth)
            return self._scrub_string_value(value)
        if isinstance(value, dict):
            return self._scrub_json_object(value, depth)
        if isinstance(value, list):
            return [self._scrub_json_values(item, depth + 1) for item in value]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # A number can still be a card or phone number.
            return value if self._scrub_string_value(str(value)) == str(value) else self.scrub_replacement
        return value

    def _scrub_json_object(self, value: Dict[str, Any], depth: int) -> Dict[str, Any]:
        """Scrub a parsed JSON object's keys and values.

        A credential key's value, or each item of its list, is replaced, and keys are scrubbed for patterns. A
        scrubbed key that clashes with another key gets a numeric suffix, so no value is lost.

        Args:
            value: The parsed JSON object
            depth: How deep in the JSON the object sits

        Returns:
            A new object with every matching key and value replaced
        """
        scrubbed: Dict[str, Any] = {}
        for key, item in value.items():
            new_key = self._scrub_string_value(key)
            if new_key != key:
                base, suffix = new_key, 1
                while new_key in scrubbed or new_key in value:
                    new_key, suffix = f"{base}_{suffix}", suffix + 1
            if self._is_sensitive_json_key(key):
                scrubbed[new_key] = self._scrub_sensitive_json_value(item, depth + 1)
            else:
                scrubbed[new_key] = self._scrub_json_values(item, depth + 1)
        return scrubbed

    def _scrub_sensitive_json_value(self, value: Any, depth: int) -> Any:
        """Hide the parsed JSON value of a credential key, or each item when it is a list.

        Args:
            value: The parsed JSON value
            depth: How deep in the JSON the value sits

        Returns:
            The replacement. ``None`` is kept, and an object is scrubbed by its own keys.

        Raises:
            _JsonTooDeepError: When the JSON is nested deeper than ``MAX_JSON_DEPTH``.
        """
        if value is None or isinstance(value, dict):
            return self._scrub_json_values(value, depth)
        if not isinstance(value, list):
            return self.scrub_replacement
        if depth > self.MAX_JSON_DEPTH:
            raise _JsonTooDeepError()
        return [self._scrub_sensitive_json_value(item, depth + 1) for item in value]

    def _is_sensitive_json_key(self, key: str) -> bool:
        """Check whether a key inside JSON names a credential.

        Matched by whole words of the key (``dbPassword``, ``x-api-key``, ``access_token``) rather than by
        substring as attribute keys are, so ordinary argument names such as ``author``, ``keyword`` or
        ``timespan`` keep their values.

        Args:
            key: The key to check

        Returns:
            True if the key names a credential, False otherwise
        """
        normalized = self._to_snake_case(key)
        if normalized in self.SENSITIVE_JSON_KEYS:
            return True
        words = normalized.split("_")
        if any(word in self.SENSITIVE_JSON_KEY_WORDS for word in words):
            return True
        return len(words) > 1 and words[-1] in ("key", "token") and words[-2] in self.SENSITIVE_KEY_QUALIFIERS

    @staticmethod
    def _to_snake_case(key: str) -> str:
        """Return the key in lower snake case: ``dbPassword`` and ``x-api-key`` as ``db_password`` and ``x_api_key``."""
        snake_case = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
        return re.sub(r"[^a-z0-9]+", "_", snake_case).strip("_")

    def _scrub_dict_value(self, value: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively scrub sensitive data from a dictionary value.

        Args:
            value: The dictionary value to scrub

        Returns:
            The scrubbed dictionary value
        """
        scrubbed_dict = {}
        for k, v in value.items():
            scrubbed_k, scrubbed_v = self._scrub_key_value(k, v)
            scrubbed_dict[scrubbed_k] = scrubbed_v
        return scrubbed_dict

    def _scrub_sensitive_list(
        self, value: Union[list, tuple], is_measurement: Optional[Callable[[Any], bool]]  # type: ignore[type-arg]
    ) -> Union[list, tuple]:  # type: ignore[type-arg]
        """Hide every item of a list under a sensitive key, except token counts and the gaps between them.

        Args:
            value: The list/tuple value to hide
            is_measurement: The key's check from :meth:`_get_measurement_check`

        Returns:
            A list/tuple of the same length. Numbers kept beside a hidden item become text, because an
            OpenTelemetry array holds one type.
        """

        def scrub_item(item: Any) -> Any:
            if isinstance(item, (list, tuple)):
                return self._scrub_sensitive_list(item, is_measurement)
            if is_measurement and (item is None or is_measurement(item)):
                return item
            return self.scrub_replacement

        items = [scrub_item(item) for item in value]
        if self.scrub_replacement in items:
            items = [str(item) if self._is_finite_number(item) else item for item in items]
        return tuple(items) if isinstance(value, tuple) else items

    def _scrub_list_value(self, value: Union[list, tuple]) -> Union[list, tuple] | None:  # type: ignore[type-arg]
        """Recursively scrub sensitive data from a list/tuple value.

        Args:
            value: The list/tuple value to scrub

        Returns:
            The scrubbed list/tuple value
        """
        scrubbed_items = []
        for item in value:
            if isinstance(item, str):
                scrubbed_items.append(self._scrub_string_value(item))
            elif isinstance(item, dict):
                scrubbed_items.append(self._scrub_dict_value(item))  # type: ignore[arg-type]
            elif isinstance(item, (list, tuple)):
                scrubbed_items.append(self._scrub_list_value(item))  # type: ignore[arg-type]
            else:
                scrubbed_items.append(item)

        return type(value)(scrubbed_items)

    def force_flush(self, timeout_millis: int = 30000) -> None:
        """Force flush - no-op for scrubbing processor."""
        return

    def shutdown(self) -> None:
        """Shutdown - no-op for scrubbing processor."""
        return
