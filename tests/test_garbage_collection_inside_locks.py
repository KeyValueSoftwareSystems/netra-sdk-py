"""Garbage collection must not freeze the process when it ends a span while an SDK lock is held.

Python can collect garbage between almost any two steps of a function. When that closes a
discarded generator that still has a span open, ``on_start`` / ``on_end`` run on the same
thread, inside whatever the thread was doing. With a plain ``threading.Lock`` held, the thread
then waits for itself, and every other thread that ends a span waits for it.

These tests make that deterministic: a trace function runs a second workload before every
line of one module, so also before every line that runs while the module's lock is held.
"""

import itertools
import sys
import threading
from collections import Counter, OrderedDict
from types import FrameType, ModuleType
from typing import Any, Callable, Iterator, List
from unittest.mock import MagicMock

import pytest
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv_ai import SpanAttributes

import netra.cache as cache_module
import netra.exporters.utils as exporter_utils_module
import netra.processors.content_gating_span_processor as content_gating_module
import netra.processors.llm_trace_identifier_span_processor as llm_trace_module
import netra.processors.root_instrument_filter_processor as root_filter_module
import netra.processors.root_span_processor as root_span_module
import netra.session_manager as session_manager_module
from netra.cache import TTLCache
from netra.content_capture import CONTENT_OVERRIDE_CONTEXT_KEY
from netra.exporters.filtering_span_exporter import FilteringSpanExporter
from netra.instrumentation.http import propagation as propagation_module
from netra.instrumentation.libraries.codex import utils as codex_module
from netra.instrumentation.libraries.livekit import audio_capture as audio_capture_module
from netra.instrumentation.libraries.livekit import call_span as call_span_module
from netra.instrumentation.libraries.livekit import trace_processor as livekit_module
from netra.instrumentation.libraries.livekit.utils import AGENT_SESSION_SPAN_NAME, LIVEKIT_SCOPE_NAME
from netra.session_manager import SessionManager

TIMEOUT_SECONDS = 5
MAX_INTERRUPTIONS_PER_LINE = 5  # each one can add items to the collection a loop goes through
LLM_MARKER = llm_trace_module.LlmTraceIdentifierSpanProcessor.DEFAULT_ROOT_MARKER_KEY


def _run_with_interruptions(module: ModuleType, work: Callable[[], None], interruption: Callable[[], None]) -> int:
    """Run ``work`` on a thread, running ``interruption`` before every line of ``module``.

    Returns how often it was interrupted. Fails, instead of hanging the suite, on a deadlock.
    """
    interruptions = 0
    visits: "Counter[int]" = Counter()
    errors: List[BaseException] = []

    def on_line(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal interruptions
        if event == "line" and visits[frame.f_lineno] < MAX_INTERRUPTIONS_PER_LINE:
            visits[frame.f_lineno] += 1
            interruptions += 1
            interruption()  # Python doesn't trace what a trace function calls
        return on_line

    def on_call(frame: FrameType, event: str, arg: Any) -> Any:
        return on_line if frame.f_code.co_filename == module.__file__ else None

    def run() -> None:
        sys.settrace(on_call)
        try:
            work()
        except BaseException as error:
            errors.append(error)
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=TIMEOUT_SECONDS)

    assert not thread.is_alive(), f"deadlock in {module.__name__}"
    assert errors == []
    assert interruptions > 0
    return interruptions


@pytest.fixture(autouse=True)
def _own_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own copy of the global locks, so a deadlock here can't hang other tests."""

    def copy(lock: Any) -> Any:
        return threading.RLock() if isinstance(lock, type(threading.RLock())) else threading.Lock()

    for module in (
        root_filter_module,
        exporter_utils_module,
        livekit_module,
        session_manager_module,
        codex_module,
        propagation_module,
    ):
        for name in [name for name in vars(module) if name.endswith("_lock")]:
            monkeypatch.setattr(module, name, copy(getattr(module, name)))
    monkeypatch.setattr(root_span_module.RootSpanProcessor, "_lock", copy(root_span_module.RootSpanProcessor._lock))
    monkeypatch.setattr(propagation_module, "_hook_destinations", OrderedDict())


@pytest.fixture
def pipeline() -> Iterator[Any]:
    """The span processors that keep state across spans, in the order ``Tracer`` installs them."""
    memory = InMemorySpanExporter()
    # No shutdown, here or at exit: after a deadlock it would wait for a processor's lock.
    provider = TracerProvider(shutdown_on_exit=False)
    processors = [
        root_filter_module.RootInstrumentFilterProcessor(set()),
        llm_trace_module.LlmTraceIdentifierSpanProcessor(),
        root_span_module.RootSpanProcessor(),
        content_gating_module.ContentGatingSpanProcessor(),
        livekit_module.SpanMappingProcessor(),
        SimpleSpanProcessor(FilteringSpanExporter(memory, [])),
    ]
    for processor in processors:
        provider.add_span_processor(processor)
    root_filter_module.ROOT_BLOCK_CANDIDATES.clear()
    root_span_module.RootSpanProcessor._root_spans.clear()
    yield provider, memory, processors
    root_filter_module.ROOT_BLOCK_CANDIDATES.clear()


def _trace_a_request(provider: TracerProvider, name: str) -> None:
    """A blocked root with an app span, an LLM span and a LiveKit call under it, content allowed."""
    app = provider.get_tracer("app")
    token = otel_context.attach(otel_context.set_value(CONTENT_OVERRIDE_CONTEXT_KEY, True, otel_context.Context()))
    try:
        with provider.get_tracer("opentelemetry.instrumentation.redis").start_as_current_span(f"{name}.blocked"):
            with app.start_as_current_span(f"{name}.app"):
                with app.start_as_current_span(f"{name}.llm") as span:
                    span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, "gpt-4o")
        with app.start_as_current_span(name):
            with app.start_as_current_span(f"{name}.llm") as span:
                span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, "gpt-4o")
            livekit = provider.get_tracer(LIVEKIT_SCOPE_NAME)
            with livekit.start_as_current_span(livekit_module.USER_TURN_SPAN_NAME, context=_call_context()):
                with livekit.start_as_current_span("user_speaking"):
                    pass
            with livekit.start_as_current_span(AGENT_SESSION_SPAN_NAME):
                pass
    finally:
        otel_context.detach(token)


def _call_context() -> otel_context.Context:
    return otel_context.set_value(call_span_module._CALL_ID_KEY, 7)


@pytest.mark.parametrize(
    "module",
    [
        root_filter_module,
        llm_trace_module,
        root_span_module,
        content_gating_module,
        exporter_utils_module,
        livekit_module,
    ],
    ids=lambda module: module.__name__.rsplit(".", 1)[-1],
)
def test_a_span_that_ends_inside_a_processor_or_exporter(pipeline: Any, module: ModuleType) -> None:
    provider, memory, processors = pipeline

    interruptions = _run_with_interruptions(
        module,
        work=lambda: _trace_a_request(provider, "request"),
        interruption=lambda: _trace_a_request(provider, "collected"),
    )

    spans = memory.get_finished_spans()
    for name, count in (("request", 1), ("collected", interruptions)):
        roots = [span for span in spans if span.name == name]
        assert len(roots) == count
        assert all(span.attributes[LLM_MARKER] is True for span in roots)
        # The blocked root was dropped and its child became the root.
        app_spans = [span for span in spans if span.name == f"{name}.app"]
        assert len(app_spans) == count
        assert all(span.parent is None for span in app_spans)
    assert not [span for span in spans if span.name.endswith(".blocked")]

    _, llm_trace, root_span, content_gating, livekit, _ = processors
    assert not llm_trace._marked_traces
    assert not root_span._root_spans
    assert not content_gating._override_span_ids
    assert not livekit._open_speaking_counts
    assert not list(livekit_module._user_turn_spans)


def test_a_root_span_that_is_being_written_to_when_an_llm_span_ends(pipeline: Any) -> None:
    """OpenTelemetry's lock on each span isn't re-entrant either, so ending a span writes to no other span."""
    provider, memory, _ = pipeline
    tracer = provider.get_tracer("app")

    def work() -> None:
        root = tracer.start_span("root", context=otel_context.Context())
        child = tracer.start_span(
            "llm", context=trace.set_span_in_context(root), attributes={"gen_ai.request.model": "gpt-4o"}
        )
        with root._lock:
            child.end()
        root.end()

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout=TIMEOUT_SECONDS)

    assert not thread.is_alive()
    root = next(span for span in memory.get_finished_spans() if span.name == "root")
    assert root.attributes[LLM_MARKER] is True


def test_a_trial_that_expires_inside_the_check_doesnt_fail_the_export(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exporter_utils_module, "_trial_blocked_at", None)
    exporter_utils_module.set_trial_blocked(True)

    def toggle() -> None:
        exporter_utils_module.set_trial_blocked(False)
        exporter_utils_module.set_trial_blocked(True)
        exporter_utils_module.set_trial_blocked(False)

    def check() -> None:
        assert isinstance(exporter_utils_module.is_trial_blocked(), bool)

    _run_with_interruptions(exporter_utils_module, check, toggle)


def _use_cache() -> Callable[[], None]:
    cache: TTLCache[str] = TTLCache()

    def use() -> None:
        cache.set("key", "value", ttl=1)
        cache.get("key")
        cache.invalidate("key")
        cache.clear()

    return use


def _use_call_registry() -> Callable[[], None]:
    registry = call_span_module._CallSpanRegistry()
    span_ids = itertools.count()

    def use() -> None:
        span_id = next(span_ids)
        registry.register(span_id, MagicMock())
        registry.unregister(span_id)

    return use


def _use_coordinator_registry() -> Callable[[], None]:
    registry = audio_capture_module.AudioCoordinatorRegistry()

    def use() -> None:
        registry.register(1, MagicMock())
        registry.get(1)
        registry.unregister(1)
        registry.pop_all()

    return use


def _use_entity_frames() -> Callable[[], None]:
    def use() -> None:
        span = MagicMock()
        SessionManager.bind_span_to_entity(span, "task", SessionManager.push_entity("task", "name"))
        SessionManager.update_span_name(span, "renamed")

    return use


def _use_codex_turns() -> Callable[[], None]:
    def use() -> None:
        codex_module.finish_open_turns_for_client(MagicMock())
        codex_module.acquire_turn("missing")

    return use


def _use_hook_destinations() -> Callable[[], None]:
    span_ids = itertools.count(1)

    def new_span() -> trace.Span:
        return trace.NonRecordingSpan(trace.SpanContext(trace_id=1, span_id=next(span_ids), is_remote=False))

    shared_span = new_span()

    def abandon_request() -> None:
        propagation_module.register_hook_destination(new_span(), "https://abandoned.example")

    for _ in range(propagation_module._HOOK_DESTINATIONS_MAX):
        abandon_request()

    def use() -> None:
        abandon_request()  # the registry is full, so this evicts the oldest entry
        for span in (shared_span, new_span()):
            propagation_module.register_hook_destination(span, "https://api.example")
            propagation_module._pop_hook_destination(trace.set_span_in_context(span))
        assert len(propagation_module._hook_destinations) <= propagation_module._HOOK_DESTINATIONS_MAX

    return use


@pytest.mark.parametrize(
    ("module", "make"),
    [
        (cache_module, _use_cache),
        (call_span_module, _use_call_registry),
        (audio_capture_module, _use_coordinator_registry),
        (session_manager_module, _use_entity_frames),
        (codex_module, _use_codex_turns),
        (propagation_module, _use_hook_destinations),
    ],
    ids=["cache", "call-spans", "audio-coordinators", "entity-frames", "codex-turns", "hook-destinations"],
)
def test_cleanup_code_that_runs_inside_a_registry(module: ModuleType, make: Callable[[], Callable[[], None]]) -> None:
    use = make()

    _run_with_interruptions(module, work=use, interruption=use)
