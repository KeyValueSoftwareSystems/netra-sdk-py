"""DSPy spans must not export provider credentials.

``dspy.LM(..., api_key=..., api_base=...)`` keeps both in ``lm.kwargs``, and the
LM wrappers used to dump the merged ``lm.kwargs`` + call kwargs into
``llm.headers`` and every bound argument into ``gen_ai.request.input``.
"""

import asyncio
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Any, Dict, NamedTuple, Optional

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv_ai import SpanAttributes

from netra.config import get_attribute_max_len
from netra.instrumentation.http import headers as headers_module
from netra.instrumentation.libraries.dspy.utils import (
    get_llm_invocation_parameters,
    redact_sensitive_arguments,
    safe_json_dumps,
)
from netra.instrumentation.libraries.dspy.wrappers import (
    LMAsyncCallWrapper,
    LMCallWrapper,
    ModuleAsyncCallWrapper,
    ModuleForwardSyncWrapper,
    PredictForwardWrapper,
    ToolCallWrapper,
)

SECRET = "sk-FAKE-SECRET-123"
PROMPT_HISTORY = "earlier prompt the LM served"
INTERNAL_HOST = "https://internal-proxy.corp/v1"


class FakeLM:
    model = "openai/gpt-4o-mini"

    def __init__(self) -> None:
        self.kwargs: Dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": 1000,
            "api_key": SECRET,
            "api_base": INTERNAL_HOST,
        }

    def __call__(self, prompt: Optional[str] = None, messages: Any = None, **kwargs: Any) -> Any:
        return ["hello"]

    async def acall(self, prompt: Optional[str] = None, messages: Any = None, **kwargs: Any) -> Any:
        return ["hello"]


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__)


def _exported_text(exporter: InMemorySpanExporter) -> str:
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    return json.dumps(dict(spans[0].attributes or {}))


@pytest.mark.unit
def test_invocation_parameters_are_allowlisted() -> None:
    params = get_llm_invocation_parameters(
        FakeLM(), {"prompt": "hi", "api_key": "sk-CALLTIME", "temperature": 0.7, "self": object()}
    )
    assert params == {"temperature": 0.7, "max_tokens": 1000}


@pytest.mark.unit
def test_redact_sensitive_arguments_redacts_credentials_recursively() -> None:
    redacted = redact_sensitive_arguments(
        {
            "prompt": "hi",
            "kwargs": {"api_key": "x", "openai_api_key": "y", "client_secret": "z", "max_tokens": 5},
            "extra_headers": {"Authorization": "Bearer t"},
        }
    )
    assert redacted == {
        "prompt": "hi",
        "kwargs": {
            "api_key": "[REDACTED]",
            "openai_api_key": "[REDACTED]",
            "client_secret": "[REDACTED]",
            "max_tokens": 5,
        },
        "extra_headers": "[REDACTED]",
    }


@pytest.mark.unit
def test_sync_lm_call_does_not_export_credentials(tracer: Any, exporter: InMemorySpanExporter) -> None:
    lm = FakeLM()
    LMCallWrapper(tracer)(lm.__call__, lm, (), {"prompt": "hi", "api_key": "sk-CALLTIME", "temperature": 0.5})

    exported = _exported_text(exporter)
    for secret in (SECRET, "sk-CALLTIME", INTERNAL_HOST):
        assert secret not in exported
    attributes = dict(exporter.get_finished_spans()[0].attributes or {})
    assert json.loads(attributes[SpanAttributes.LLM_HEADERS]) == {"temperature": 0.5, "max_tokens": 1000}


@pytest.mark.unit
def test_async_lm_call_does_not_export_credentials(tracer: Any, exporter: InMemorySpanExporter) -> None:
    lm = FakeLM()
    asyncio.run(LMAsyncCallWrapper(tracer)(lm.acall, lm, (), {"prompt": "hi", "api_key": "sk-CALLTIME"}))

    exported = _exported_text(exporter)
    for secret in (SECRET, "sk-CALLTIME", INTERNAL_HOST):
        assert secret not in exported


# Named and placed like ``dspy.clients.lm.LM`` so it is recognised as a DSPy LM.
DSPyLM = type("LM", (FakeLM,), {"__module__": "dspy.clients.lm"})


class _OpaqueClient:
    """Not an LM, but carries a credential in its attributes."""

    def __init__(self) -> None:
        self.kwargs = {"api_key": SECRET, "temperature": 0.1}


def _predict_forward(**kwargs: Any) -> Dict[str, str]:
    return {"answer": "42"}


@pytest.mark.unit
@pytest.mark.parametrize("lm_factory", [DSPyLM, FakeLM, _OpaqueClient], ids=["dspy-lm", "lm-like", "opaque"])
def test_predict_lm_argument_does_not_export_credentials(
    tracer: Any, exporter: InMemorySpanExporter, lm_factory: Any
) -> None:
    lm = lm_factory()
    lm.history = [{"prompt": PROMPT_HISTORY}] if isinstance(lm, FakeLM) else None
    instance = type("Predict", (), {"signature": None})()

    PredictForwardWrapper(tracer)(_predict_forward, instance, (), {"question": "q", "lm": lm})

    exported = json.dumps([dict(span.attributes or {}) for span in exporter.get_finished_spans()])
    for secret in (SECRET, INTERNAL_HOST):
        assert secret not in exported


@pytest.mark.unit
def test_a_dspy_lm_is_recorded_by_model_name_only(tracer: Any, exporter: InMemorySpanExporter) -> None:
    lm = DSPyLM()
    lm.history = [{"prompt": PROMPT_HISTORY}]
    instance = type("Predict", (), {"signature": None})()

    PredictForwardWrapper(tracer)(_predict_forward, instance, (), {"question": "q", "lm": lm})

    exported = json.dumps([dict(span.attributes or {}) for span in exporter.get_finished_spans()])
    assert PROMPT_HISTORY not in exported
    assert FakeLM.model in exported


@pytest.mark.unit
def test_module_forward_lm_argument_does_not_export_credentials(tracer: Any, exporter: InMemorySpanExporter) -> None:
    instance = type("MyModule", (), {})()

    ModuleForwardSyncWrapper(tracer)(lambda *a, **k: "ok", instance, (), {"question": "q", "lm": DSPyLM()})

    exported = json.dumps([dict(span.attributes or {}) for span in exporter.get_finished_spans()])
    for secret in (SECRET, INTERNAL_HOST):
        assert secret not in exported


class _Options(NamedTuple):
    api_key: str
    region: str


class _DictObject:
    """Converted to JSON through its ``dict()`` method."""

    def dict(self) -> Dict[str, Any]:
        return {"nested": ({"api_key": SECRET},), "region": "eu"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [
        {"api_key": SECRET},
        {"config": {"api_key": SECRET, "temperature": 0.3}},
        {"options": ({"api_key": SECRET},)},
        {"options": _Options(api_key=SECRET, region="eu")},
        {"options": _DictObject()},
        {"options": MappingProxyType({"api_key": SECRET})},
        {"default_headers": {"X-Api-Key": SECRET}},
    ],
    ids=["argument", "config", "tuple", "namedtuple", "dict-method", "mapping-proxy", "headers"],
)
@pytest.mark.parametrize("wrapper", [PredictForwardWrapper, ModuleForwardSyncWrapper, ToolCallWrapper])
def test_credentials_in_inputs_and_outputs_are_not_exported(
    tracer: Any, exporter: InMemorySpanExporter, wrapper: Any, arguments: Dict[str, Any]
) -> None:
    instance = type("Anything", (), {"signature": None, "name": "tool", "desc": ""})()

    result = wrapper(tracer)(lambda **kwargs: kwargs, instance, (), {"question": "q", **arguments})

    assert result == {"question": "q", **arguments}
    exported = _exported_text(exporter)
    assert SECRET not in exported
    attributes = dict(exporter.get_finished_spans()[0].attributes or {})
    assert "question" in attributes["gen_ai.request.input"]
    assert "question" in attributes["gen_ai.response.output"]


@pytest.mark.unit
def test_an_argument_that_cannot_be_serialized_hides_neither_the_rest_nor_a_credential() -> None:
    client = _OpaqueClient()
    circular: Dict[str, Any] = {"client": client}
    circular["self"] = circular

    dumped = json.loads(safe_json_dumps({"question": "q", "api_key": SECRET, "state": circular}))

    assert dumped == {
        "question": "q",
        "api_key": "[REDACTED]",
        "state": {"client": {"kwargs": {"api_key": "[REDACTED]", "temperature": 0.1}}, "self": "<dict>"},
    }


def _record(value: Any) -> Any:
    return json.loads(safe_json_dumps({"question": "q", "value": value}))


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        *("api_key", "apiKey", "openaiApiKey", "api_key_1", "accessToken", "clientSecret", "auth", "credential"),
        *("credentials", "signature", "pwd", "password", "secrets", "authorization", "api_base", "base_url"),
        *("headers", "extra_headers", "defaultHeaders", "baseUrl"),
    ],
)
def test_an_argument_named_like_a_credential_keeps_its_name_only(name: str) -> None:
    assert json.loads(safe_json_dumps({"question": "q", name: SECRET})) == {"question": "q", name: "[REDACTED]"}


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        *("sort_key", "page_token", "pageToken", "cache_key", "primary_key", "answer_key", "max_tokens", "author"),
        *("code", "pass", "assertion"),
    ],
)
def test_an_argument_that_only_resembles_a_credential_is_recorded(name: str) -> None:
    assert json.loads(safe_json_dumps({name: "visible"})) == {name: "visible"}


@pytest.mark.unit
def test_a_name_listed_in_netra_redact_headers_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        headers_module, "get_active_config", lambda: SimpleNamespace(redact_headers=frozenset({"code"}))
    )
    assert json.loads(safe_json_dumps({"code": "visible"})) == {"code": "[REDACTED]"}


@pytest.mark.unit
def test_max_completion_tokens_is_exported() -> None:
    assert get_llm_invocation_parameters(FakeLM(), {"max_completion_tokens": 64})["max_completion_tokens"] == 64


@dataclass
class _SlottedConfig:
    __slots__ = ("api_key", "region")
    api_key: str
    region: str


@dataclass(frozen=True)
class _PlainConfig:
    api_key: str
    region: str


class _SlottedClient:
    __slots__ = ("api_key", "region", "unset")

    def __init__(self) -> None:
        self.api_key = SECRET
        self.region = "eu"

    def __repr__(self) -> str:
        return f"_SlottedClient(api_key={self.api_key!r})"


class _ReprOnly:
    __slots__ = ()

    def __repr__(self) -> str:
        return f"_ReprOnly({SECRET})"


@pytest.mark.unit
@pytest.mark.parametrize(
    "make",
    [
        lambda: _SlottedConfig(api_key=SECRET, region="eu"),
        lambda: _PlainConfig(api_key=SECRET, region="eu"),
        _SlottedClient,
    ],
    ids=["slotted-dataclass", "dataclass", "slots"],
)
def test_an_object_is_recorded_field_by_field(make: Any) -> None:
    assert _record(make())["value"] == {"api_key": "[REDACTED]", "region": "eu"}


@pytest.mark.unit
def test_a_set_of_namedtuples_is_recorded_field_by_field() -> None:
    assert _record({_Options(api_key=SECRET, region="eu")})["value"] == [{"api_key": "[REDACTED]", "region": "eu"}]


@pytest.mark.unit
def test_an_object_without_readable_fields_is_recorded_by_type_name() -> None:
    assert _record(_ReprOnly()) == {"question": "q", "value": "<_ReprOnly>"}


@pytest.mark.unit
def test_the_fields_of_a_dspy_example_are_redacted() -> None:
    example_class = type("Example", (), {"__module__": "dspy.primitives.example"})
    example = example_class()
    example._store = {"question": "nested", "api_key": SECRET}

    assert _record(example)["value"] == {"question": "nested", "api_key": "[REDACTED]"}


class _LazyMapping(Mapping[str, Any]):
    """Loads its content on first use, over a connection that is down."""

    def __getitem__(self, key: str) -> Any:
        raise ConnectionError("store unavailable")

    def __iter__(self) -> Iterator[str]:
        raise ConnectionError("store unavailable")

    def __len__(self) -> int:
        raise ConnectionError("store unavailable")


class _UnboundProxy:
    """Like a ``werkzeug.local.LocalProxy`` outside its context: every access raises, even ``isinstance``."""

    @property
    def __class__(self) -> type:
        raise RuntimeError("working outside of context")


class _BrokenDump:
    def model_dump(self) -> Dict[str, Any]:
        raise ValueError("not ready")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("make", "recorded"),
    [
        (_LazyMapping, "<_LazyMapping>"),
        (_UnboundProxy, "<_UnboundProxy>"),
        (_BrokenDump, "<_BrokenDump>"),
        (lambda: 10**5000, "<int>"),
        (lambda: {("a", 1): "x"}, {"('a', 1)": "x"}),
    ],
    ids=["lazy-mapping", "proxy", "failing-dump", "huge-int", "tuple-key"],
)
def test_a_value_json_cannot_hold_does_not_hide_the_others(make: Any, recorded: Any) -> None:
    assert _record(make()) == {"question": "q", "value": recorded}


@pytest.mark.unit
@pytest.mark.parametrize("make", [_LazyMapping, _UnboundProxy, _BrokenDump])
def test_an_unreadable_argument_does_not_stop_the_users_module(
    tracer: Any, exporter: InMemorySpanExporter, make: Any
) -> None:
    async def acall(**kwargs: Any) -> str:
        return "42"

    instance = type("MyModule", (), {})()
    value = make()

    result = asyncio.run(ModuleAsyncCallWrapper(tracer)(acall, instance, (), {"question": "why", "value": value}))
    assert result == "42"
    assert ModuleForwardSyncWrapper(tracer)(lambda **kw: kw["value"], instance, (), {"value": value}) is value

    assert "why" in (exporter.get_finished_spans()[0].attributes or {})["gen_ai.request.input"]


@pytest.mark.unit
def test_a_large_or_self_referencing_value_is_read_only_up_to_the_attribute_limit() -> None:
    reads = 0

    class Vector(list):  # type: ignore[type-arg]
        def __iter__(self) -> Iterator[Any]:
            nonlocal reads
            for item in super().__iter__():
                reads += 1
                yield item

    safe_json_dumps({"vector": Vector(range(get_attribute_max_len() * 5))})
    assert reads <= get_attribute_max_len() + 1

    node: Dict[str, Any] = {}
    for index in range(12):  # 12 references to itself would otherwise be 12! paths
        node[str(index)] = [node, {"parent": node}]
    assert json.loads(safe_json_dumps(node))["0"] == ["<dict>", {"parent": "<dict>"}]


@pytest.mark.unit
def test_a_class_argument_is_recorded_by_name() -> None:
    assert "_OpaqueClient" in json.loads(safe_json_dumps({"response_format": _OpaqueClient}))["response_format"]


@pytest.mark.unit
def test_calling_a_tool_prints_nothing(tracer: Any, capsys: pytest.CaptureFixture[str]) -> None:
    instance = type("Tool", (), {"name": "search", "desc": ""})()

    ToolCallWrapper(tracer)(lambda **kwargs: "ok", instance, (), {"api_key": SECRET})

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
