"""Tests for the repairs applied after traceloop instrumentations."""

import functools
import subprocess
import sys
import textwrap
import types
from typing import Any, Generator

import pytest
import wrapt

from netra.instrumentation.traceloop_fixups import (
    _LANGCHAIN_MIDDLEWARE_HOOKS,
    _LANGCHAIN_MIDDLEWARE_MODULE,
    apply_traceloop_fixups,
    remove_langchain_middleware_hook_wrappers,
)


def _passthrough(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return wrapped(*args, **kwargs)


@pytest.fixture
def fake_middleware_module(monkeypatch: pytest.MonkeyPatch) -> Generator[type, None, None]:
    """Install a stand-in for ``langchain.agents.middleware.types`` in ``sys.modules``."""

    class AgentMiddleware:
        pass

    for hook_name in _LANGCHAIN_MIDDLEWARE_HOOKS:
        setattr(AgentMiddleware, hook_name, lambda self, *args, **kwargs: None)

    module = types.ModuleType(_LANGCHAIN_MIDDLEWARE_MODULE)
    module.AgentMiddleware = AgentMiddleware  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _LANGCHAIN_MIDDLEWARE_MODULE, module)
    yield AgentMiddleware


@pytest.mark.unit
def test_wrapped_hooks_make_every_hook_look_overridden(fake_middleware_module: type) -> None:
    """Documents the bug the fixup exists for: wrapping breaks LangChain's override test."""
    base = fake_middleware_module

    class OnlyBeforeModel(base):  # type: ignore[valid-type, misc]
        def before_model(self, *args: Any, **kwargs: Any) -> None:
            return None

    wrapt.wrap_function_wrapper(base, "after_model", _passthrough)

    assert OnlyBeforeModel.after_model is not base.after_model


@pytest.mark.unit
def test_fixup_restores_langchain_override_detection(fake_middleware_module: type) -> None:
    base = fake_middleware_module
    originals = {name: vars(base)[name] for name in _LANGCHAIN_MIDDLEWARE_HOOKS}

    class OnlyBeforeModel(base):  # type: ignore[valid-type, misc]
        def before_model(self, *args: Any, **kwargs: Any) -> None:
            return None

    for hook_name in _LANGCHAIN_MIDDLEWARE_HOOKS:
        wrapt.wrap_function_wrapper(base, hook_name, _passthrough)

    remove_langchain_middleware_hook_wrappers()

    for hook_name in _LANGCHAIN_MIDDLEWARE_HOOKS:
        assert vars(base)[hook_name] is originals[hook_name]
    assert OnlyBeforeModel.before_model is not base.before_model
    assert OnlyBeforeModel.after_model is base.after_model
    assert OnlyBeforeModel.before_agent is base.before_agent


@pytest.mark.unit
def test_fixup_leaves_non_wrapt_decorators_alone(fake_middleware_module: type) -> None:
    base = fake_middleware_module

    def hook(self: Any) -> None:
        return None

    @functools.wraps(hook)
    def decorated(self: Any) -> None:
        return hook(self)

    base.before_model = decorated  # type: ignore[attr-defined]

    remove_langchain_middleware_hook_wrappers()

    assert vars(base)["before_model"] is decorated


@pytest.mark.unit
def test_fixup_is_a_no_op_when_langchain_was_never_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, _LANGCHAIN_MIDDLEWARE_MODULE, raising=False)

    remove_langchain_middleware_hook_wrappers()

    assert _LANGCHAIN_MIDDLEWARE_MODULE not in sys.modules


@pytest.mark.unit
def test_fixups_run_only_for_the_instrument_they_repair(fake_middleware_module: type) -> None:
    base = fake_middleware_module
    wrapt.wrap_function_wrapper(base, "after_model", _passthrough)

    apply_traceloop_fixups("OPENAI")
    assert isinstance(vars(base)["after_model"], wrapt.ObjectProxy)

    apply_traceloop_fixups("LANGCHAIN")
    assert not isinstance(vars(base)["after_model"], wrapt.ObjectProxy)


_AGENT_GRAPH_SCRIPT = textwrap.dedent(
    """
    import sys

    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    if sys.argv[1] == "instrumented":
        from netra.instrumentation.wiring.activation import apply_traceloop_instrumentation

        apply_traceloop_instrumentation("LANGCHAIN", should_enrich_metrics=False)

    class OnlyBeforeModel(AgentMiddleware):
        def before_model(self, state, runtime):
            return None

    class OnlyAfterModel(AgentMiddleware):
        def after_model(self, state, runtime):
            return None

    agent = create_agent(
        GenericFakeChatModel(messages=iter([])),
        tools=[],
        middleware=[OnlyBeforeModel(), OnlyAfterModel()],
    )
    print(sorted(agent.get_graph().nodes))
    """
)


def _agent_graph_nodes(mode: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", _AGENT_GRAPH_SCRIPT, mode],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.integration
def test_langchain_instrumentation_does_not_add_agent_graph_nodes() -> None:
    """A traced agent must have the same graph, and so the same step cost, as an untraced one."""
    pytest.importorskip("langchain.agents.middleware")
    pytest.importorskip("opentelemetry.instrumentation.langchain")
    pytest.importorskip("traceloop.sdk")

    assert _agent_graph_nodes("instrumented") == _agent_graph_nodes("plain")
