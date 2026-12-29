import json
from datetime import date, time, timedelta
from decimal import Decimal
from inspect import signature
from pathlib import PurePath
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Set, Tuple, Union
from uuid import UUID

from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.util.types import AttributeValue

from netra.config import get_attribute_max_len
from netra.instrumentation.http.headers import (
    REDACTED,
    SENSITIVE_HEADERS,
    get_configured_sensitive_headers,
    is_sensitive_header,
    normalize_header_name,
)
from netra.instrumentation.message_builder import build_messages, content_text
from netra.instrumentation.span_utils import should_send_prompts
from netra.netra_logger import get_logger

logger = get_logger(__name__)

# Constants for span kinds
SPAN_KIND_LLM = "llm"
SPAN_KIND_CHAIN = "chain"
SPAN_KIND_RETRIEVER = "retriever"
SPAN_KIND_EMBEDDING = "embedding"


def should_suppress_instrumentation() -> bool:
    """Check if instrumentation should be suppressed"""
    return context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is True


def is_dspy_language_model(obj: Any) -> bool:
    """Return whether *obj* is a ``dspy.LM`` / ``dspy.BaseLM``.

    Matched by class name and module rather than ``isinstance`` so this works
    without importing DSPy.
    """
    return _is_dspy_instance(obj, "LM", "BaseLM")


def _is_dspy_instance(obj: Any, *class_names: str) -> bool:
    """Return whether the class of *obj* is, or derives from, a DSPy class with one of these names."""
    return any(cls.__name__ in class_names and (cls.__module__ or "").startswith("dspy") for cls in type(obj).__mro__)


def describe_language_model(lm: Any) -> Dict[str, Any]:
    """Return the only part of an LM object safe to export: its model name.

    ``lm.kwargs`` holds ``api_key`` and ``api_base``, and ``lm.history`` every
    prompt and response it has served, so the object is never dumped whole.
    """
    return {"model": getattr(lm, "model", None)}


# Built-in types whose ``repr`` shows only their own value.
_PRINTABLE_TYPES = (date, time, timedelta, Decimal, UUID, PurePath, complex, range)

# Objects nested deeper than this are recorded by type name.
_MAX_DEPTH = 50

# Python refuses to convert longer integers to text (its limit is 4300 digits).
_MAX_INT_BITS = 10_000


def _type_name(obj: Any) -> str:
    """Return the text recorded for a value that can't be shown."""
    return f"<{type(obj).__name__}>"


def text_or_type_name(obj: Any) -> str:
    """Return ``str(obj)``, or the type name when that raises."""
    try:
        return str(obj)
    except Exception:
        return _type_name(obj)


def _read_object(obj: Any) -> Any:
    """Return the data of an object that JSON has no form for.

    An object is read field by field, so that credentials in it are found by name. Its
    ``repr`` is never used: it can show a credential (``Config(api_key='...')``).
    """
    if _is_dspy_instance(obj, "Example"):  # and ``Prediction``
        return getattr(obj, "_store", {})
    if isinstance(obj, type):  # e.g. a Pydantic model passed as ``response_format``
        return type.__repr__(obj)
    if isinstance(obj, _PRINTABLE_TYPES):
        return repr(obj)
    if isinstance(obj, (bytes, bytearray)):
        return repr(obj[: get_attribute_max_len()])
    for method_name in ("model_dump", "dict", "tolist"):  # Pydantic 2, Pydantic 1 and similar, NumPy
        method = getattr(obj, method_name, None)
        if callable(method):
            return method()
    slots = _read_slots(obj)
    if hasattr(obj, "__dict__"):
        return {**slots, **obj.__dict__}
    return slots or _type_name(obj)


def _read_slots(obj: Any) -> Dict[str, Any]:
    """Return the values an object keeps in ``__slots__``."""
    values: Dict[str, Any] = {}
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for name in (slots,) if isinstance(slots, str) else slots:
            attribute = f"_{cls.__name__.lstrip('_')}{name}" if name.startswith("__") and name[-2:] != "__" else name
            if name not in ("__dict__", "__weakref__") and hasattr(obj, attribute):
                values[name] = getattr(obj, attribute)
    return values


class _JsonConverter:
    """Turns one recorded value into plain JSON data, without credentials.

    Never raises: a value that can't be read is recorded as its type name, and so is a value
    inside itself. The work is bounded by the attribute length limit: each item takes at
    least one character, so later items would be cut from the attribute anyway.
    """

    def __init__(self) -> None:
        self._sensitive = _get_sensitive_argument_names()
        self._items_left = get_attribute_max_len()
        self._open_ids: Set[int] = set()  # the containers around the current value

    def convert(self, value: Any) -> Any:
        if value is None or type(value) in (str, float, bool):
            return value
        if id(value) in self._open_ids or len(self._open_ids) >= _MAX_DEPTH:
            return _type_name(value)
        self._open_ids.add(id(value))
        try:  # even isinstance() can raise, on a proxy object
            return self._convert(value)
        except Exception:
            logger.debug("DSPy: could not read a value of type %s", type(value).__name__, exc_info=True)
            return _type_name(value)
        finally:
            self._open_ids.discard(id(value))

    def _convert(self, value: Any) -> Any:
        if isinstance(value, (str, float)):
            return value
        if isinstance(value, int):
            return value if value.bit_length() <= _MAX_INT_BITS else _type_name(value)
        if self._items_left <= 0:
            return _type_name(value)
        if is_dspy_language_model(value):
            return describe_language_model(value)
        if isinstance(value, tuple) and hasattr(value, "_asdict"):  # a namedtuple, whose field names JSON would lose
            value = value._asdict()
        if isinstance(value, Mapping):
            return self._convert_mapping(value)
        if isinstance(value, (list, tuple, set, frozenset)):
            return self._convert_items(value)
        return self.convert(_read_object(value))

    def _convert_mapping(self, mapping: Mapping[Any, Any]) -> Dict[Any, Any]:
        converted: Dict[Any, Any] = {}
        for key, value in mapping.items():
            self._items_left -= 1
            is_sensitive = isinstance(key, str) and _is_sensitive_argument_name(key, self._sensitive)
            converted[self._convert_key(key)] = REDACTED if is_sensitive else self.convert(value)
        return converted

    def _convert_items(self, items: Iterable[Any]) -> List[Any]:
        converted: List[Any] = []
        for item in items:
            if self._items_left <= 0:
                break
            self._items_left -= 1
            converted.append(self.convert(item))
        return converted

    @staticmethod
    def _convert_key(key: Any) -> Union[str, int, float, None]:
        if key is None or isinstance(key, (str, int, float)):
            return key
        if isinstance(key, tuple) and all(part is None or isinstance(part, (str, int, float)) for part in key):
            return repr(key)
        return _type_name(key)


def redact_sensitive_arguments(obj: Any) -> Any:
    """Return *obj* as plain JSON data, with the values of credential-like names replaced by ``[REDACTED]``."""
    return _JsonConverter().convert(obj)


def safe_json_dumps(obj: Any) -> str:
    """
    Serialize any object to JSON for recording. Never raises.

    Every DSPy input and output is recorded through here, so this is where credentials
    are redacted. A value that can't be read is recorded as its type name.
    """
    return json.dumps(redact_sensitive_arguments(obj))


def flatten_attributes(mapping: Mapping[str, Any]) -> Iterator[Tuple[str, AttributeValue]]:
    """
    Flatten nested dictionaries and lists into dot-notation attribute key-value pairs.

    Example:
        {"a": {"b": 1}, "c": [{"d": 2}]} -> [("a.b", 1), ("c.0.d", 2)]
    """
    for key, value in mapping.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            for sub_key, sub_value in flatten_attributes(value):
                yield f"{key}.{sub_key}", sub_value
        elif isinstance(value, list) and any(isinstance(item, Mapping) for item in value):
            for index, sub_mapping in enumerate(value):
                if isinstance(sub_mapping, Mapping):
                    for sub_key, sub_value in flatten_attributes(sub_mapping):
                        yield f"{key}.{index}.{sub_key}", sub_value
                else:
                    yield f"{key}.{index}", sub_mapping
        else:
            # Convert to string if it's not a primitive type
            if isinstance(value, (str, int, float, bool)):
                yield key, value
            else:
                yield key, str(value)


def bind_arguments(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """
    Bind arguments to method signature, handling both positional and keyword arguments.
    This ensures consistent argument extraction regardless of how they're passed.
    """
    try:
        method_signature = signature(method)
        bound_args = method_signature.bind(*args, **kwargs)
        bound_args.apply_defaults()
        return dict(bound_args.arguments)
    except Exception:
        # Fallback if signature binding fails
        return kwargs


def convert_to_dict(obj: Any) -> Any:
    """
    Recursively converts objects to dicts if they have conversion methods.
    Handles nested lists and dictionaries. Never raises: a value that can't be
    converted, or that contains itself, becomes its type name.
    """
    return _convert_to_dict(obj, frozenset())


def _convert_to_dict(obj: Any, parent_ids: FrozenSet[int]) -> Any:
    if obj is None or type(obj) in (str, int, float, bool):
        return obj
    if id(obj) in parent_ids or len(parent_ids) >= _MAX_DEPTH:
        return _type_name(obj)
    try:
        if isinstance(obj, (str, int, float, type)):
            return obj
        if is_dspy_language_model(obj):
            return describe_language_model(obj)
        if hasattr(obj, "model_dump") and callable(obj.model_dump):
            return obj.model_dump()
        elif hasattr(obj, "to_dict") and callable(obj.to_dict):
            return obj.to_dict()
        elif hasattr(obj, "dict") and callable(obj.dict):
            return obj.dict()
        elif hasattr(obj, "__dict__"):
            return obj.__dict__
        parent_ids = parent_ids | {id(obj)}
        if isinstance(obj, dict):
            return {key: _convert_to_dict(value, parent_ids) for key, value in obj.items()}
        elif isinstance(obj, tuple) and hasattr(obj, "_asdict"):  # keep field names, so credentials are found by name
            return _convert_to_dict(obj._asdict(), parent_ids)
        elif isinstance(obj, (list, tuple)):
            return [_convert_to_dict(item, parent_ids) for item in obj]
    except Exception:
        logger.debug("DSPy: could not convert a value of type %s", type(obj).__name__, exc_info=True)
        return _type_name(obj)
    return obj


def get_llm_model_name(lm: Any) -> Optional[str]:
    """
    Extract model name from DSPy LM instance.
    DSPy stores model in various attributes depending on version.
    """
    # Try different attribute names
    for attr in ["model_name", "model", "name"]:
        if (model_name := getattr(lm, attr, None)) is not None:
            return str(model_name)
    return None


# Only these invocation parameters are exported. ``lm.kwargs`` also carries
# provider credentials and endpoints (``api_key``, ``api_base``), so an
# allowlist is used rather than a denylist of provider-specific key names.
ALLOWED_INVOCATION_PARAMETERS = frozenset(
    {
        "model",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "n",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "response_format",
    }
)

# Redacted on top of the rule for headers and query parameters. They hold endpoints.
_SENSITIVE_ARGUMENT_NAMES = frozenset({"api-base", "apibase", "base-url", "baseurl"})

# Secrets as query parameters, or by the ``-key`` rule, but ordinary data in a DSPy program.
_NON_SENSITIVE_ARGUMENT_NAMES = frozenset({"code", "pass", "assertion", "primary-key", "answer-key"})


def _get_sensitive_argument_names() -> FrozenSet[str]:
    """Return the explicit names to redact. ``NETRA_REDACT_HEADERS`` wins over the exceptions, as for headers."""
    built_in = (SENSITIVE_HEADERS | _SENSITIVE_ARGUMENT_NAMES) - _NON_SENSITIVE_ARGUMENT_NAMES
    return built_in | get_configured_sensitive_headers()


def _is_sensitive_argument_name(name: str, sensitive: FrozenSet[str]) -> bool:
    """Return whether an argument may hold credentials or an endpoint.

    ``sensitive`` comes from ``_get_sensitive_argument_names``, looked up once per recorded value.
    """
    normalized = normalize_header_name(name)
    if normalized in sensitive or normalized.endswith("headers"):  # ``extra_headers``, ``defaultHeaders``
        return True
    return normalized not in _NON_SENSITIVE_ARGUMENT_NAMES and is_sensitive_header(name, sensitive)


def get_llm_invocation_parameters(lm: Any, call_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Merge LM instance kwargs with call-time kwargs to get the exported invocation parameters.

    Only ``ALLOWED_INVOCATION_PARAMETERS`` are kept, so credentials such as
    ``api_key`` and ``api_base`` never reach span attributes.
    """
    lm_kwargs = getattr(lm, "kwargs", {})
    if not isinstance(lm_kwargs, dict):
        lm_kwargs = {}

    # Merge with call-level kwargs taking precedence
    merged = {**lm_kwargs, **call_kwargs}
    return {k: v for k, v in merged.items() if k in ALLOWED_INVOCATION_PARAMETERS}


def extract_llm_input_messages(arguments: Mapping[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Extract structured input from LLM call arguments as a single (key, value) pair."""
    if not should_send_prompts():
        return
    entries = []
    try:
        if isinstance(prompt := arguments.get("prompt"), str):
            entries.append({"role": "user", "content": prompt})
        elif isinstance(messages := arguments.get("messages"), list):
            for message in messages:
                if not isinstance(message, dict):
                    continue
                role = message.get("role", "user")
                content = message.get("content")
                if content is not None:
                    entries.append({"role": role, "content": content_text(content)})
        input_messages = build_messages(entries) if entries else None
    except Exception:
        # Runs before the user's call, which must go ahead whatever its messages hold.
        logger.debug("DSPy: could not read the input messages", exc_info=True)
        return
    if input_messages is not None:
        yield "input", input_messages


def extract_llm_output_messages(response: Any) -> Iterator[Tuple[str, Any]]:
    """Extract structured output from LLM response as a single (key, value) pair."""
    if not should_send_prompts():
        return
    entries = []
    if isinstance(response, list):
        for message in response:
            if isinstance(message, str):
                entries.append({"role": "assistant", "content": message})
    elif isinstance(response, str):
        entries.append({"role": "assistant", "content": response})
    elif hasattr(response, "choices"):
        try:
            response_dict = convert_to_dict(response)
            for choice in response_dict.get("choices", []):
                if isinstance(choice, dict):
                    if message := choice.get("message"):
                        role = message.get("role", "assistant")
                        content = message.get("content")
                        if content:
                            entry = {"role": role, "content": content_text(content)}
                            if finish_reason := choice.get("finish_reason"):
                                entry["finish_reason"] = finish_reason
                            entries.append(entry)
        except Exception:
            pass
    if entries:
        yield "output", build_messages(entries)


def extract_usage_info(response: Any) -> Iterator[Tuple[str, Any]]:
    """
    Extract token usage information from LLM response.
    """
    try:
        response_dict = convert_to_dict(response)
        if usage := response_dict.get("usage"):
            if isinstance(usage, dict):
                # Handle various usage field names
                prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
                completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
                total_tokens = usage.get("total_tokens")

                if prompt_tokens is not None:
                    yield f"{SpanAttributes.LLM_USAGE_PROMPT_TOKENS}", prompt_tokens
                if completion_tokens is not None:
                    yield f"{SpanAttributes.LLM_USAGE_COMPLETION_TOKENS}", completion_tokens
                if total_tokens is not None:
                    yield f"{SpanAttributes.LLM_USAGE_TOTAL_TOKENS}", total_tokens
    except Exception:
        pass


def get_predict_span_name(instance: Any) -> str:
    """
    Gets the name for the Predict span, combining class name with signature name.
    Example: "Predict(UserDefinedSignature).forward"
    """
    class_name = instance.__class__.__name__
    if (signature := getattr(instance, "signature", None)) and (signature_name := get_signature_name(signature)):
        return f"DSPy.{class_name}({signature_name}).forward"
    return f"DSPy.{class_name}.forward"


def get_signature_name(signature: Any) -> Optional[str]:
    """
    A best-effort attempt to get the name of a DSPy signature.
    """
    if (qual_name := getattr(signature, "__qualname__", None)) is None:
        return None
    return str(qual_name.split(".")[-1])


def get_input_value_from_method(method: Callable[..., Any], *args: Any, **kwargs: Any) -> str:
    """
    Parses a method call's inputs into a JSON string.
    Ensures consistent output regardless of positional vs keyword arguments.
    """
    try:
        method_signature = signature(method)
        first_parameter_name = next(iter(method_signature.parameters), None)
        signature_contains_self = first_parameter_name in ["self"]

        bound_arguments = method_signature.bind(
            *([None] if signature_contains_self else []),
            *args,
            **kwargs,
        )

        return safe_json_dumps(
            {
                **{
                    argument_name: argument_value
                    for argument_name, argument_value in bound_arguments.arguments.items()
                    if argument_name not in ["self", "kwargs"]
                },
                **bound_arguments.arguments.get("kwargs", {}),
            }
        )
    except Exception:
        # Fallback to simple serialization
        return safe_json_dumps({"args": args, "kwargs": kwargs})


def prediction_to_output_dict(prediction: Any, signature: Any) -> Dict[str, Any]:
    """
    Parse the prediction to extract output fields based on signature.
    """
    output = {}
    try:
        if hasattr(signature, "output_fields"):
            for output_field_name in signature.output_fields:
                if hasattr(prediction, "get") and callable(prediction.get):
                    if (prediction_value := prediction.get(output_field_name)) is not None:
                        output[output_field_name] = prediction_value
                elif hasattr(prediction, output_field_name):
                    output[output_field_name] = getattr(prediction, output_field_name)
        else:
            # Fallback: try to convert prediction to dict
            output = convert_to_dict(prediction)
    except Exception:
        output = {"result": prediction}

    return output
