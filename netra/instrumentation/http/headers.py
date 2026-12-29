"""The one list of HTTP headers Netra must never record, and how to apply it.

Four instrumentations record request or response headers on a span: ``httpx``
and ``requests`` from a string mapping, ``fastapi`` and ``agno`` from raw ASGI
``(name, value)`` byte pairs. They each used to carry a private copy of the
same frozenset, which makes the set a credential leak waiting on the next
divergence -- adding ``x-amz-security-token`` to one copy redacts it on one
transport and exports it on the other three.

The set lives here so there is exactly one place to add to. The two sanitizers
differ only in the shape they read from, not in policy.

One rule decides which names are secret, for headers and for URL query
parameters (``url.py``): the name is in the explicit set, or one of its
segments is a credential word (``x-goog-api-key``, ``x-session-token``) or ends
in one (``apikey``, ``x-authtoken``), unless it is a known exception such as
``cache-key``. Names are compared with ``_`` folded to ``-``, so ``api_key`` and
``api-key`` are the same name -- which is also how the upstream OTel
instrumentations record headers. Whole segments, not substrings, so rate-limit
headers such as ``x-ratelimit-remaining-tokens`` stay readable. The value of a header
that holds a URL, such as ``location``, is redacted like any other URL.
"""

from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Tuple

from netra.config import get_active_config

REDACTED = "[REDACTED]"

SENSITIVE_HEADERS: FrozenSet[str] = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "apikey",
        "x-apikey",
        "api-keys",
        "x-api-keys",
        "auth",
        "x-auth",
        "x-auth-token",
        "proxy-authorization",
        "x-goog-api-key",
        "x-amz-security-token",
        "ocp-apim-subscription-key",
        "x-csrf-token",
        "x-xsrf-token",
        # Mostly query parameters: OAuth codes and assertions, and Azure's signature.
        "code",
        "sig",
        "client-assertion",
        "assertion",
        "auth-code",
        "authorization-code",
        "code-verifier",
        "samlresponse",
        "bearer",
        "otp",
        "pass",
    }
)

# Any name containing one of these as a whole ``-``/``_``-separated segment is redacted.
SENSITIVE_NAME_SEGMENTS: FrozenSet[str] = frozenset(
    {"signature", "credential", "credentials", "secrets", "passwd", "pwd", "passphrase", "jwt"}
)

# Redacted only as the last segment: ``x-cookie`` and ``x-serverless-authorization`` hold
# credentials, ``cookie-consent-type`` and ``authorization-id`` don't.
SENSITIVE_LAST_SEGMENTS: FrozenSet[str] = frozenset({"authorization", "cookie"})

# A segment that is or ends in one of these is redacted too, which covers run-together
# names (``apikey``, ``authtoken``, ``clientsecret``).
SENSITIVE_SEGMENT_SUFFIXES: Tuple[str, ...] = ("key", "token", "secret", "password")

# Ordinary words that happen to end in one of the suffixes.
_NON_SENSITIVE_SEGMENTS: FrozenSet[str] = frozenset(
    {"monkey", "turkey", "donkey", "hotkey", "hockey", "jockey", "whiskey"}
)

# Names that match the segment rule but carry no credential. Compared without a leading ``x-``
# or separators, so ``pageToken`` is ``page-token``.
NON_SENSITIVE_NAMES: FrozenSet[str] = frozenset(
    {
        "idempotency-key",
        "sec-websocket-key",
        "access-control-allow-credentials",
        "cache-key",
        "surrogate-key",
        "partition-key",
        "sort-key",
        "page-token",
        "next-page-token",
        "token-count",
        # OAuth's ``token_type=bearer`` / ``token_type_hint=refresh_token``
        "token-type",
        "token-type-hint",
    }
)

# Headers with one of these segments hold a URL (``location``, ``referer``, ``x-original-url``),
# whose own secrets are redacted.
_URL_SEGMENTS: FrozenSet[str] = frozenset(
    {"callback", "link", "location", "referer", "referrer", "refresh", "uri", "url"}
)

_NON_SENSITIVE_JOINED_NAMES: FrozenSet[str] = frozenset(name.replace("-", "") for name in NON_SENSITIVE_NAMES)


def normalize_header_name(name: str) -> str:
    """Return *name* lower-cased with ``_`` folded to ``-``, the form every lookup uses."""
    return name.lower().replace("_", "-")


def _is_sensitive_segment(segment: str) -> bool:
    """Return whether one ``-``/``_``-separated piece of a lower-cased name marks it as a credential."""
    if segment in SENSITIVE_NAME_SEGMENTS:
        return True
    return segment.endswith(SENSITIVE_SEGMENT_SUFFIXES) and segment not in _NON_SENSITIVE_SEGMENTS


def get_configured_sensitive_headers() -> FrozenSet[str]:
    """Return the active config's ``redact_headers``, empty before ``Netra.init()``."""
    extras = getattr(get_active_config(), "redact_headers", None)
    if not isinstance(extras, frozenset):
        return frozenset()
    return frozenset(normalize_header_name(name) for name in extras)


def get_sensitive_headers() -> FrozenSet[str]:
    """Return :data:`SENSITIVE_HEADERS` plus the names from :func:`get_configured_sensitive_headers`."""
    return SENSITIVE_HEADERS | get_configured_sensitive_headers()


def is_sensitive_header(name: str, sensitive: Optional[FrozenSet[str]] = None) -> bool:
    """Return whether the value of a header or query parameter must be redacted.

    Args:
        name: The header or parameter name, in any case.
        sensitive: The explicit name set to check, from :func:`get_sensitive_headers`.
            Looked up when omitted.

    Returns:
        True when the name (with ``_`` read as ``-``) is in the explicit set, which
        includes ``NETRA_REDACT_HEADERS`` and so wins over the exceptions, or when a
        segment is a credential word and the name is not in :data:`NON_SENSITIVE_NAMES`.
    """
    normalized = normalize_header_name(name)
    if normalized in (get_sensitive_headers() if sensitive is None else sensitive):
        return True
    if normalized.removeprefix("x-").replace("-", "") in _NON_SENSITIVE_JOINED_NAMES:
        return False
    segments = normalized.split("-")
    return segments[-1] in SENSITIVE_LAST_SEGMENTS or any(_is_sensitive_segment(segment) for segment in segments)


def redact_header_value(name: str, value: Any, sensitive: Optional[FrozenSet[str]] = None) -> Any:
    """Return what to record as the value of one header.

    Args:
        name: The header name, in any case.
        value: The header's value. ``requests`` allows bytes as well as text.
        sensitive: See :func:`is_sensitive_header`.

    Returns:
        :data:`REDACTED` for a credential, the value without its secret parameters when the
        header holds a URL, and otherwise the value unchanged.
    """
    from netra.instrumentation.http.url import redact_url_secrets  # it imports this module

    if is_sensitive_header(name, sensitive):
        return REDACTED
    if _URL_SEGMENTS.isdisjoint(normalize_header_name(name).split("-")):
        return value
    if isinstance(value, bytes):
        return redact_url_secrets(value.decode("latin-1")).encode("latin-1")
    return redact_url_secrets(value) if isinstance(value, str) else value


def sanitize_header_mapping(headers: Mapping[str, str]) -> Dict[str, str]:
    """Redact sensitive values in a string-keyed header mapping.

    Args:
        headers: A mapping of header names to values, as ``httpx.Headers`` and
            ``requests``' ``CaseInsensitiveDict`` both provide.

    Returns:
        A new dict with the values from :func:`redact_header_value`. Header
        names are returned as the mapping yielded them.
    """
    sensitive = get_sensitive_headers()
    return {name: redact_header_value(name, value, sensitive) for name, value in headers.items()}


def sanitize_asgi_headers(raw_headers: Iterable[Tuple[bytes, bytes]]) -> Dict[str, str]:
    """Redact sensitive values in raw ASGI header pairs.

    Args:
        raw_headers: ``(name_bytes, value_bytes)`` tuples from an ASGI scope or
            response-start message.

    Returns:
        A dict mapping lower-cased header names to the values from
        :func:`redact_header_value`. Values are decoded as latin-1,
        which is the encoding the ASGI spec defines for header bytes.
    """
    sensitive = get_sensitive_headers()
    sanitized: Dict[str, str] = {}
    for name_bytes, value_bytes in raw_headers:
        name = name_bytes.decode("latin-1").lower()
        sanitized[name] = redact_header_value(name, value_bytes.decode("latin-1"), sensitive)
    return sanitized
