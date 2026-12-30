"""An installed library that Netra cannot trace is reported once, and never breaks the application."""

import logging
import warnings
from typing import Any, Collection, Iterator, List

import pytest
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor

from netra.instrumentation.instruments import InstrumentSet
from netra.instrumentation.wiring import activation
from netra.instrumentation.wiring.activation import Activation, apply_custom_instrumentation, run_activation
from netra.instrumentation.wiring.registry import InstrumentorSpec
from netra.netra_logger import NOTICE_LOGGER_NAME


class _Instrumentor(BaseInstrumentor):  # type: ignore[misc]
    """Each test sets the version range that the instrumentor supports, or the error it fails with."""

    supported = "wrapt >= 1.0"
    error: Any = None

    def instrumentation_dependencies(self) -> Collection[str]:
        return (self.supported,)

    def _instrument(self, **kwargs: Any) -> None:
        if self.error is not None:
            raise self.error

    def _uninstrument(self, **kwargs: Any) -> None:
        pass


@pytest.fixture(autouse=True)
def fake_instrumentor(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make Cohere's entry use the instrumentor above, for a distribution that is always installed."""
    spec = InstrumentorSpec(("wrapt",), __name__, _Instrumentor.__name__)
    monkeypatch.setattr(activation, "CUSTOM_INSTRUMENTORS", {InstrumentSet.COHEREAI: (spec,)})
    monkeypatch.setattr(activation, "_reported_untraced", set())
    yield
    if _Instrumentor().is_instrumented_by_opentelemetry:
        _Instrumentor().uninstrument()


@pytest.fixture(autouse=True)
def notices_reach_caplog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo ``debug_mode``, which another test file may have left on: Netra then prints its records itself."""
    monkeypatch.setattr(logging.getLogger("netra"), "propagate", True)


def _activate() -> None:
    run_activation(Activation("COHEREAI", lambda: apply_custom_instrumentation(InstrumentSet.COHEREAI)))


def _notices(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [record.getMessage() for record in caplog.records if record.name == NOTICE_LOGGER_NAME]


def _wrapt_version() -> str:
    import wrapt

    return str(wrapt.__version__)


def test_unsupported_version_is_reported_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Instrumentor, "supported", "wrapt < 0.1")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _activate()
        _activate()

    assert _notices(caplog) == [
        f"Netra does not trace COHEREAI: wrapt {_wrapt_version()} is installed, but Netra supports wrapt < 0.1"
    ]
    assert not _Instrumentor().is_instrumented_by_opentelemetry


def test_failing_instrumentation_is_reported_once_without_the_errors_text(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Instrumentor, "error", ValueError("invalid api_key=sk-secret"))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _activate()
        _activate()

    assert _notices(caplog) == [
        f"Netra does not trace COHEREAI: wrapt {_wrapt_version()} could not be instrumented (ValueError); "
        "use debug_mode=True for details"
    ]


def test_traced_library_is_not_reported(caplog: pytest.LogCaptureFixture) -> None:
    _activate()

    assert _notices(caplog) == []
    assert _Instrumentor().is_instrumented_by_opentelemetry


def test_missing_library_is_not_reported(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Instrumentor, "supported", "netra-no-such-library >= 1.0")

    _activate()

    assert _notices(caplog) == []


def test_notice_is_visible_outside_debug_mode() -> None:
    assert logging.getLogger(NOTICE_LOGGER_NAME).isEnabledFor(logging.WARNING)
