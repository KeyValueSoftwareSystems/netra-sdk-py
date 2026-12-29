"""Redact credentials and secret query parameters from URLs before they are recorded.

``opentelemetry.util.http.remove_url_credentials`` only strips ``user:pass@``.
API keys, presigned signatures and OAuth codes travel in the query string
(``?key=AIza...``, ``X-Amz-Signature=...``, ``sig=...``, ``?code=...``) and were
exported verbatim in ``http.url`` / ``input.url``.

Upstream ``redact_url`` is not used: its key list is short and case-sensitive,
and it re-encodes the whole query through ``parse_qs``/``urlencode``, which
drops blank values and changes encoding. This module edits the query as a
string so a URL with nothing to redact comes back byte-identical.
"""

import re
from typing import FrozenSet
from urllib.parse import unquote_plus

from netra.instrumentation.http.headers import get_sensitive_headers, is_sensitive_header

REDACTED_VALUE = "REDACTED"

# ``user:pass@`` before the host. Matched as text, so an unparsable URL is covered and
# the rest of the URL is left as it was.
_USERINFO = re.compile(r"^([^/?#]*//)[^/?#]*@")

_PARAMETER_START = re.compile(r"[?#]")


def is_sensitive_query_param(name: str, sensitive: FrozenSet[str]) -> bool:
    """Return whether a query parameter's value must be redacted, by the same rule as headers.

    Args:
        name: The raw (still percent-encoded) parameter name.
        sensitive: The explicit name set, from ``get_sensitive_headers``.
    """
    return is_sensitive_header(unquote_plus(name).strip(), sensitive)


def redact_query_secrets(params: str) -> str:
    """Redact sensitive values in an ``&``-separated ``name=value`` string.

    Args:
        params: A query string or fragment, which may hold a route or a leading ``?``
            before its parameters.

    Returns:
        The same string with sensitive values replaced by :data:`REDACTED_VALUE`;
        every other byte, including order, encoding and blank values, is kept.
    """
    if "=" not in params:
        return params
    sensitive = get_sensitive_headers()
    parts = params.split("&")
    changed = False
    for index, part in enumerate(parts):
        # A second ``?`` or ``#`` starts another parameter (``x=1?code=...``, ``#/route?code=...``).
        # Everything after the first secret name in the part is redacted: its value may contain them too.
        start = 0
        for piece in _PARAMETER_START.split(part):
            name, _, value = piece.partition("=")
            if value and is_sensitive_query_param(name, sensitive):
                parts[index] = f"{part[:start]}{name}={REDACTED_VALUE}"
                changed = True
                break
            start += len(piece) + 1
    return "&".join(parts) if changed else params


def redact_url_secrets(url: str) -> str:
    """Strip userinfo credentials and redact secret query and fragment parameters.

    Args:
        url: The URL to sanitize.

    Returns:
        The sanitized URL. A URL with no credentials and no sensitive parameters
        is returned unchanged.
    """
    url = _USERINFO.sub(rf"\1{REDACTED_VALUE}:{REDACTED_VALUE}@", url)

    base, hash_sep, fragment = url.partition("#")
    path, query_sep, query = base.partition("?")
    if query:
        query = redact_query_secrets(query)
    if fragment:
        fragment = redact_query_secrets(fragment)
    return f"{path}{query_sep}{query}{hash_sep}{fragment}"
