"""Utilities shared by Netra's span processors."""

from typing import Any, Dict, Mapping, Optional

from opentelemetry.attributes import BoundedAttributes
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.util.types import AttributeValue


def rebuild_attributes(
    old: Optional[Mapping[str, AttributeValue]], attributes: Mapping[str, AttributeValue]
) -> Mapping[str, AttributeValue]:
    """Return *attributes* as an immutable replacement for *old*, keeping its limits and dropped count.

    Args:
        old: The attributes being replaced, from a span or an event.
        attributes: The complete new attribute mapping.

    Returns:
        A ``BoundedAttributes`` when *old* is one, otherwise a plain dict.
    """
    if not isinstance(old, BoundedAttributes):
        return dict(attributes)

    kwargs: Dict[str, Any] = {}
    # Only OTel versions that still use the flag store it; passing it on newer ones is deprecated.
    if hasattr(old, "_extended_attributes"):
        kwargs["extended_attributes"] = old._extended_attributes
    new = BoundedAttributes(
        maxlen=old.maxlen,
        attributes=attributes,
        immutable=True,
        max_value_len=old.max_value_len,
        **kwargs,
    )
    new.dropped = old.dropped
    rebuilt: Mapping[str, AttributeValue] = new
    return rebuilt


def replace_span_attributes(span: ReadableSpan, attributes: Mapping[str, AttributeValue]) -> None:
    """Replace an ended span's attributes, keeping its limits and dropped count.

    OTel >=1.43 freezes ``span._attributes`` before ``on_end``, so mutating it raises
    ``TypeError``. Assigning a new ``BoundedAttributes`` is the one write that works on
    every supported version, and every processor's ``on_end`` (and the exporter) receives
    the same span object, so later readers see the replacement.

    Args:
        span: The ended span.
        attributes: The complete new attribute mapping.

    Raises:
        TypeError: If the span has no ``_attributes`` (an OTel internals change), so the
            caller's error handling logs it instead of the rewrite silently not happening.
    """
    if not hasattr(span, "_attributes"):
        span_id = getattr(getattr(span, "context", None), "span_id", None)
        raise TypeError(f"Span {span_id!r} has no _attributes; cannot rewrite its attributes")

    span._attributes = rebuild_attributes(span._attributes, attributes)
