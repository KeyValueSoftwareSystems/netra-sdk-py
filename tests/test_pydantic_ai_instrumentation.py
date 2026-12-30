"""Pydantic AI runs against the installed library, with its own fake models.

Netra used to replace ``run_sync`` with its own event loop handling, to return its own objects instead
of the library's, and to count the tokens of a run on several spans. Netra's backend prices each span
by the model and the tokens on it, and adds up the trace, so each reply has to be counted exactly once.
"""

import asyncio
import gc
import weakref
from typing import Any, Callable, Dict, Iterator, List, Tuple, Type

import pytest
from opentelemetry import trace
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from netra.instrumentation.libraries.pydantic_ai import NetraPydanticAIInstrumentor
from netra.instrumentation.libraries.pydantic_ai_slim import NetraPydanticAISlimInstrumentor

pydantic_ai = pytest.importorskip("pydantic_ai", exc_type=ImportError)

from pydantic_ai.exceptions import ModelHTTPError, UsageLimitExceeded  # noqa: E402
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart  # noqa: E402
from pydantic_ai.models.fallback import FallbackModel  # noqa: E402
from pydantic_ai.models.function import DeltaToolCall, FunctionModel  # noqa: E402
from pydantic_ai.models.test import TestModel  # noqa: E402
from pydantic_ai.result import StreamedRunResult  # noqa: E402
from pydantic_ai.run import AgentRunResult  # noqa: E402
from pydantic_ai.usage import RequestUsage, UsageLimits  # noqa: E402

pytestmark = pytest.mark.usefixtures("loopback_only")

PROMPT_TOKENS = "gen_ai.usage.prompt_tokens"
COMPLETION_TOKENS = "gen_ai.usage.completion_tokens"


@pytest.fixture(params=[NetraPydanticAIInstrumentor, NetraPydanticAISlimInstrumentor], ids=["full", "slim"])
def instrumentor_class(request: Any) -> Type[BaseInstrumentor]:
    return request.param


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter: InMemorySpanExporter) -> Any:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test")


@pytest.fixture(autouse=True)
def instrumentor(instrumentor_class: Any, exporter: InMemorySpanExporter) -> Iterator[BaseInstrumentor]:
    """Instrument without the check of the installed distribution, which is the slim one or the full one."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = instrumentor_class()
    instrumentor._instrument(tracer_provider=provider)
    yield instrumentor
    instrumentor._uninstrument()


def _agent(**kwargs: Any) -> Any:
    agent: Any = pydantic_ai.Agent(TestModel(custom_output_text="Hello"), **kwargs)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return "Sunny"

    return agent


def _failing_agent() -> Any:
    def fail(*args: Any) -> Any:
        raise ConnectionError("model is down")

    return pydantic_ai.Agent(FunctionModel(fail))


def _spans(exporter: InMemorySpanExporter) -> Dict[str, Any]:
    return {span.name.removeprefix("pydantic_ai."): span for span in exporter.get_finished_spans()}


def _is_priced(attribute: str) -> bool:
    return attribute.startswith(("gen_ai.usage.", "llm.usage."))


def _priced(exporter: InMemorySpanExporter) -> List[Tuple[Any, int, int]]:
    """The model, the prompt tokens and the completion tokens of each span that Netra's backend prices."""
    priced = []
    for span in exporter.get_finished_spans():
        if any(_is_priced(attribute) for attribute in span.attributes):
            assert span.name in ("pydantic_ai.node.call_tools", "pydantic_ai.model_response")
            assert span.attributes["gen_ai.request.model"] == span.attributes["gen_ai.response.model"]
            model = span.attributes["gen_ai.request.model"]
            priced.append((model, int(span.attributes[PROMPT_TOKENS]), int(span.attributes[COMPLETION_TOKENS])))
    return priced


def _replies(messages: List[Any]) -> List[Tuple[Any, int, int]]:
    """What :func:`_priced` has to give for *messages*."""
    replies = [message for message in messages if isinstance(message, ModelResponse)]
    return [(reply.model_name, reply.usage.input_tokens, reply.usage.output_tokens) for reply in replies]


def _reply(prompt_tokens: int, tool: str = "") -> ModelResponse:
    """A model reply that calls *tool*, or answers "Hello"."""
    part = ToolCallPart(tool, {}) if tool else TextPart("Hello")
    return ModelResponse(parts=[part], usage=RequestUsage(input_tokens=prompt_tokens, output_tokens=1))


def _model(name: str, *replies: Any) -> FunctionModel:
    """A model that gives *replies* one after the other, or raises those that are errors."""
    remaining = iter(replies)

    def reply(*args: Any) -> ModelResponse:
        reply = next(remaining)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return FunctionModel(reply, model_name=name)


def _streaming_model(name: str = "big") -> FunctionModel:
    """A model that calls the tool ``look_up``, and then answers "Hello there" in two pieces."""

    async def stream(messages: List[Any], info: Any) -> Any:
        if any(part.part_kind == "tool-return" for message in messages for part in message.parts):
            yield "Hello "
            yield "there"
        else:
            yield {0: DeltaToolCall(name="look_up", json_args="{}")}

    return FunctionModel(stream_function=stream, model_name=name)


def _text_model() -> FunctionModel:
    async def stream(messages: List[Any], info: Any) -> Any:
        yield "Hello "
        yield "there"

    return FunctionModel(stream_function=stream, model_name="big")


def _agent_with_tool(model: Any, look_up: Callable[..., Any] = lambda: "found", **kwargs: Any) -> Any:
    agent: Any = pydantic_ai.Agent(model, **kwargs)
    agent.tool_plain(name="look_up")(look_up)
    return agent


def _assert_failed(span: Any, message: str) -> None:
    assert span.status.status_code == StatusCode.ERROR
    assert [e.attributes["exception.message"] for e in span.events if e.name == "exception"] == [message]


async def _stream(agent: Any, texts: List[str], error: Any = None) -> Any:
    async with agent.run_stream("hi") as result:
        async for text in result.stream_text():
            texts.append(text)
            if error is not None:
                raise error
        return result


def test_run(exporter: Any) -> None:
    result = asyncio.run(_agent().run("hi"))

    assert type(result) is AgentRunResult
    assert result.output == "Hello"
    assert _priced(exporter) == _replies(result.all_messages())
    spans = _spans(exporter)
    assert spans["agent.run"].status.status_code == StatusCode.OK
    assert "Hello" in spans["agent.run"].attributes["output"]
    assert spans["agent.iter"].parent.span_id == spans["agent.run"].context.span_id


def test_run_sync(exporter: Any) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = _agent().run_sync("hi")
        assert asyncio.get_event_loop_policy().get_event_loop() is loop
        assert not loop.is_closed()
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert type(result) is AgentRunResult
    assert result.output == "Hello"
    assert _priced(exporter) == _replies(result.all_messages())
    spans = _spans(exporter)
    assert spans["agent.run"].parent.span_id == spans["agent.run_sync"].context.span_id
    assert spans["agent.run_sync"].status.status_code == StatusCode.OK


def test_run_sync_inside_a_running_loop_raises_the_librarys_error(instrumentor: Any) -> None:
    async def run(agent: Any) -> Any:
        return agent.run_sync("hi")

    errors = []
    for is_instrumented in (True, False):
        if not is_instrumented:
            instrumentor._uninstrument()
        with pytest.raises(Exception) as error:
            asyncio.run(run(_agent()))
        errors.append((type(error.value), str(error.value)))
        gc.collect()

    assert errors[0] == errors[1]


def test_run_stream(exporter: Any) -> None:
    texts: List[str] = []
    result = asyncio.run(_stream(_agent(), texts))

    assert type(result) is StreamedRunResult
    assert texts[-1] == "Hello"
    assert _priced(exporter) == _replies(result.all_messages())
    assert len(_priced(exporter)) == 2
    spans = _spans(exporter)
    assert spans["agent.run_stream"].status.status_code == StatusCode.OK
    assert spans["agent.iter"].parent.span_id == spans["agent.run_stream"].context.span_id


def test_run_stream_leaves_no_span_current(tracer: Any) -> None:
    async def run() -> None:
        with tracer.start_as_current_span("app") as app:
            async with _agent().run_stream("hi") as result:
                await result.get_output()
            assert trace.get_current_span() is app

    asyncio.run(run())


def test_each_reply_is_counted_with_its_own_model(exporter: Any) -> None:
    big = _model("big", _reply(5000, tool="look_up"), ModelHTTPError(503, "big"))
    agent = _agent_with_tool(FallbackModel(big, _model("mini", _reply(10))))

    assert asyncio.run(agent.run("hi")).output == "Hello"

    assert _priced(exporter) == [("big", 5000, 1), ("mini", 10, 1)]


def test_cached_tokens_are_recorded_on_the_reply_that_used_them(exporter: Any) -> None:
    """The prompt tokens include them: Netra's backend subtracts both to get what costs the full rate."""
    usage = RequestUsage(input_tokens=1000, cache_read_tokens=900, cache_write_tokens=50, output_tokens=1)
    first = ModelResponse(parts=[ToolCallPart("look_up", {})], usage=usage)

    asyncio.run(_agent_with_tool(_model("big", first, _reply(200))).run("hi"))

    replies = [span.attributes for span in exporter.get_finished_spans() if PROMPT_TOKENS in span.attributes]
    names = (PROMPT_TOKENS, "gen_ai.usage.cache_read_input_tokens", "gen_ai.usage.cache_creation_input_tokens")
    assert [tuple(int(reply[name]) for name in names) for reply in replies] == [(1000, 900, 50), (200, 0, 0)]


@pytest.mark.parametrize("is_shared", [False, True], ids=["own_usage", "shared_usage"])
def test_agent_called_by_a_tool_counts_only_its_own_replies(exporter: Any, is_shared: bool) -> None:
    child = pydantic_ai.Agent(_model("mini", _reply(1000)))
    parent: Any = pydantic_ai.Agent(_model("big", _reply(100, tool="ask"), _reply(200)))

    @parent.tool
    async def ask(ctx: pydantic_ai.RunContext) -> str:
        return (await child.run("hi", usage=ctx.usage if is_shared else None)).output

    asyncio.run(parent.run("hi"))

    assert sorted(_priced(exporter)) == [("big", 100, 1), ("big", 200, 1), ("mini", 1000, 1)]


def test_rejected_output_is_counted_with_the_retry(exporter: Any) -> None:
    agent = pydantic_ai.Agent(_model("big", _reply(100), _reply(200)))
    rejected = []

    @agent.output_validator
    def reject_once(output: str) -> str:
        if not rejected:
            rejected.append(output)
            raise pydantic_ai.ModelRetry("Try again")
        return output

    asyncio.run(agent.run("hi"))

    assert _priced(exporter) == [("big", 100, 1), ("big", 200, 1)]


@pytest.mark.parametrize("entry_point", ["run", "run_stream", "iter"])
def test_reply_rejected_before_its_node_is_counted(exporter: Any, entry_point: str) -> None:
    capabilities = pytest.importorskip("pydantic_ai.capabilities", reason="This release has no capabilities")
    calls: List[Any] = []

    class RejectFirstReply(capabilities.AbstractCapability):  # type: ignore[misc, name-defined]
        async def after_model_request(self, ctx: Any, *, request_context: Any, response: Any) -> Any:
            calls.append(response)
            if len(calls) == 1:
                raise pydantic_ai.ModelRetry("Try again")
            return response

    agent = _agent_with_tool(_streaming_model(), capabilities=[RejectFirstReply()])

    async def call() -> None:
        if entry_point == "run_stream":
            await _stream(agent, [])
        elif entry_point == "run":
            await agent.run("hi", event_stream_handler=_read_events)
        else:
            async with agent.iter("hi") as run:
                async for node in run:
                    if pydantic_ai.Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for _ in stream:
                                pass

    asyncio.run(call())

    assert len(calls) > 1
    assert _priced(exporter) == _replies(calls)


async def _read_events(ctx: Any, events: Any) -> None:
    async for _ in events:
        pass


def test_run_with_an_event_handler_counts_each_reply_once(exporter: Any) -> None:
    result = asyncio.run(_agent_with_tool(_streaming_model()).run("hi", event_stream_handler=_read_events))

    assert len(_priced(exporter)) == 2
    assert _priced(exporter) == _replies(result.all_messages())


def test_replies_of_an_earlier_run_are_not_counted_again(exporter: Any) -> None:
    history = asyncio.run(_agent().run("hi")).all_messages()
    exporter.clear()

    result = asyncio.run(_agent_with_tool(_model("big", _reply(100))).run("and now?", message_history=history))
    assert _priced(exporter) == [("big", 100, 1)]
    exporter.clear()

    async def continue_stream() -> Any:
        async with _agent_with_tool(_streaming_model()).run_stream("hi", message_history=result.all_messages()) as run:
            await run.get_output()
        return run

    new_messages = asyncio.run(continue_stream()).new_messages()
    assert _priced(exporter) == _replies(new_messages)


def test_history_that_ends_with_a_reply_is_not_counted(exporter: Any) -> None:
    earlier = [pydantic_ai.messages.ModelRequest(parts=[pydantic_ai.messages.UserPromptPart("hi")]), _reply(7000)]

    asyncio.run(_agent_with_tool(_model("big", _reply(100))).run(message_history=earlier))

    assert _priced(exporter) == []


@pytest.mark.parametrize("step", ["prepare", "request"])
@pytest.mark.skipif(
    "suspended" not in getattr(getattr(pydantic_ai.messages, "ModelResponseState", None), "__args__", ()),
    reason="This release has no suspended replies",
)
def test_suspended_reply_of_an_earlier_run_is_not_counted_when_resuming_it_fails(exporter: Any, step: str) -> None:
    suspended = _reply(100)
    suspended.state = "suspended"
    history = [ModelRequest(parts=[UserPromptPart("hi")]), suspended]
    agent = _failing_agent()

    async def prepare(ctx: Any, tool: Any) -> Any:
        if step == "prepare":
            raise ConnectionError("tools are down")
        return tool

    agent.tool_plain(name="look_up", prepare=prepare)(lambda: "found")

    with pytest.raises(ConnectionError):
        asyncio.run(agent.run(message_history=history))

    assert _priced(exporter) == []


def test_same_reply_object_sent_twice_is_counted_twice(exporter: Any) -> None:
    cached = _reply(100, tool="look_up")

    asyncio.run(_agent_with_tool(_model("big", cached, cached, _reply(5))).run("hi"))

    assert _priced(exporter) == [("big", 100, 1), ("big", 100, 1), ("big", 5, 1)]


@pytest.mark.parametrize("is_manual", [False, True], ids=["async_for", "next"])
def test_iterating_a_run_counts_each_reply_once(exporter: Any, is_manual: bool) -> None:
    async def iterate() -> None:
        async with _agent_with_tool(_model("big", _reply(100, tool="look_up"), _reply(200))).iter("hi") as run:
            if not is_manual:
                async for _ in run:
                    pass
                return
            node = run.next_node
            while type(node).__name__ != "End":
                node = await run.next(node)

    asyncio.run(iterate())

    assert _priced(exporter) == [("big", 100, 1), ("big", 200, 1)]
    names = [span.name for span in exporter.get_finished_spans()]
    assert names.count("pydantic_ai.node.call_tools") == 2
    assert "pydantic_ai.model_response" not in names


def test_run_that_fails_counts_the_replies_it_got(exporter: Any) -> None:
    model = _model("big", _reply(100, tool="look_up"), ConnectionError("model is down"))

    with pytest.raises(ConnectionError, match="model is down"):
        _agent_with_tool(model).run_sync("hi")

    assert _priced(exporter) == [("big", 100, 1)]


def test_reply_that_exceeds_the_token_limit_is_counted(exporter: Any) -> None:
    agent = _agent_with_tool(_model("big", _reply(100, tool="look_up"), _reply(9000)))

    with pytest.raises(UsageLimitExceeded):
        agent.run_sync("hi", usage_limits=UsageLimits(total_tokens_limit=5000))

    assert _priced(exporter) == [("big", 100, 1), ("big", 9000, 1)]


def test_token_limit_exceeded_by_an_agent_that_a_tool_runs_is_counted_once(exporter: Any) -> None:
    child = pydantic_ai.Agent(_model("mini", _reply(9000)))

    async def look_up() -> str:
        return (await child.run("hi", usage_limits=UsageLimits(total_tokens_limit=5000))).output

    with pytest.raises(UsageLimitExceeded):
        _agent_with_tool(_model("big", _reply(100, tool="look_up")), look_up).run_sync("hi")

    assert sorted(_priced(exporter)) == [("big", 100, 1), ("mini", 9000, 1)]


def test_token_limit_exceeded_by_an_agent_that_prepares_a_request_is_counted_once(exporter: Any) -> None:
    """The error passes through both runs, and the outer one has started a step that has no reply yet."""
    inner = pydantic_ai.Agent(_model("small", _reply(1000)))
    outer = pydantic_ai.Agent(_model("big", _reply(10)))

    async def prepare(ctx: Any, tool: Any) -> Any:
        await inner.run("hi", usage_limits=UsageLimits(input_tokens_limit=500))
        return tool

    @outer.tool_plain(prepare=prepare)
    def look_up() -> str:
        return "found"

    with pytest.raises(UsageLimitExceeded):
        asyncio.run(outer.run("hi"))

    assert _priced(exporter) == [("small", 1000, 1)]


def test_cancelled_run_counts_the_replies_it_got(exporter: Any) -> None:
    async def look_up() -> str:
        await asyncio.sleep(5)
        return "found"

    async def run() -> None:
        agent = _agent_with_tool(_model("big", _reply(100, tool="look_up")), look_up)
        await asyncio.wait_for(agent.run("hi"), timeout=0.2)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run())

    assert _priced(exporter) == [("big", 100, 1)]


@pytest.mark.parametrize("ending", ["read", "left_early", "fails"])
def test_run_stream_counts_each_reply_once(exporter: Any, ending: str) -> None:
    async def run() -> Any:
        async with _agent_with_tool(_streaming_model()).run_stream("hi") as result:
            if ending == "read":
                async for _ in result.stream_text(debounce_by=None):
                    pass
            if ending == "fails":
                raise ValueError("app bug")

    if ending == "fails":
        with pytest.raises(ValueError, match="app bug"):
            asyncio.run(run())
    else:
        asyncio.run(run())

    first, last = _priced(exporter)
    assert first[0] == last[0] == "big"
    assert min(first[1], first[2], last[1], last[2]) > 0
    names = [span.name for span in exporter.get_finished_spans()]
    assert names.count("pydantic_ai.model_response") + names.count("pydantic_ai.node.call_tools") == 2


def test_agent_run_while_streaming_is_counted_apart(exporter: Any) -> None:
    async def run() -> Any:
        async with _agent_with_tool(_streaming_model()).run_stream("hi") as result:
            await pydantic_ai.Agent(_model("mini", _reply(1000))).run("hi")
            async with _agent_with_tool(_streaming_model("other")).run_stream("hi") as other:
                await other.get_output()
            await result.get_output()
        return result, other

    result, other = asyncio.run(run())

    expected = [("mini", 1000, 1), *_replies(result.all_messages()), *_replies(other.all_messages())]
    assert len(expected) == 5
    assert sorted(_priced(exporter)) == sorted(expected)


def test_reply_that_exceeds_the_limit_of_an_agent_run_while_streaming_is_counted_apart(exporter: Any) -> None:
    async def run() -> Any:
        async with pydantic_ai.Agent(_text_model()).run_stream("hi") as result:
            with pytest.raises(UsageLimitExceeded):
                limits = UsageLimits(total_tokens_limit=500)
                await pydantic_ai.Agent(_model("mini", _reply(1000))).run("hi", usage_limits=limits)
            await result.get_output()
        return result

    result = asyncio.run(run())

    assert _priced(exporter) == [("mini", 1000, 1), *_replies(result.all_messages())]
    assert len(_priced(exporter)) == 2


def test_streamed_reply_is_not_counted_again_when_the_next_request_fails(exporter: Any) -> None:
    async def stream(messages: List[Any], info: Any) -> Any:
        if len(messages) > 1:
            raise ConnectionError("model is down")
        yield {0: DeltaToolCall(name="look_up", json_args="{}")}

    async def run() -> None:
        async with _agent_with_tool(FunctionModel(stream_function=stream)).iter("hi") as agent_run:
            async for node in agent_run:
                if pydantic_ai.Agent.is_model_request_node(node):
                    async with node.stream(agent_run.ctx) as events:
                        async for _ in events:
                            pass

    with pytest.raises(ConnectionError):
        asyncio.run(run())

    assert len(_priced(exporter)) == 1


@pytest.mark.skipif(not hasattr(pydantic_ai.Agent, "run_stream_events"), reason="This release has no run_stream_events")
def test_reply_that_run_stream_events_leaves_early_is_counted(exporter: Any) -> None:
    async def run() -> None:
        async with _agent_with_tool(_streaming_model()).run_stream_events("hi") as events:
            async for event in events:
                if type(event).__name__ == "FinalResultEvent":
                    break

    asyncio.run(run())

    first, unfinished = _priced(exporter)
    assert first[0] == unfinished[0] == "big"
    assert unfinished[1] > 0


@pytest.mark.parametrize("error", [ValueError, asyncio.CancelledError])
def test_streamed_reply_that_the_application_stops_is_counted(exporter: Any, error: Type[BaseException]) -> None:
    async def run() -> None:
        async with pydantic_ai.Agent(_streaming_model()).iter("hi") as agent_run:
            async for node in agent_run:
                if pydantic_ai.Agent.is_model_request_node(node):
                    async with node.stream(agent_run.ctx) as stream:
                        async for _ in stream:
                            raise error()

    with pytest.raises(error):
        asyncio.run(run())

    ((model, prompt_tokens, _),) = _priced(exporter)
    assert (model, prompt_tokens > 0) == ("big", True)


@pytest.mark.skipif(not hasattr(pydantic_ai.Agent, "run_stream_sync"), reason="This release has no run_stream_sync")
def test_run_stream_sync_counts_each_reply_once(exporter: Any) -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = _agent_with_tool(_streaming_model()).run_stream_sync("hi")
        output = result.get_output()
        replies = _replies(result.all_messages())
        priced_after_reading = _priced(exporter)
        del result
        gc.collect()
        loop.run_until_complete(loop.shutdown_asyncgens())
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert output == "Hello there"
    assert len(replies) == 2
    # Pydantic AI 1.x never leaves the run, so its spans may not end. The replies are counted anyway.
    assert priced_after_reading == replies
    assert _priced(exporter) == replies


@pytest.mark.parametrize("entry_point", ["iter", "run_stream"])
def test_failed_run_does_not_keep_the_error_in_memory(entry_point: str) -> None:
    class AppError(Exception):
        pass

    async def fail() -> None:
        if entry_point == "run_stream":
            await _stream(_agent(), [], AppError())
        async with _agent().iter("hi"):
            raise AppError()

    def fail_and_forget() -> Any:
        try:
            asyncio.run(fail())
        except AppError as e:
            return weakref.ref(e)

    gc.collect()
    gc.disable()
    try:
        error = fail_and_forget()
        # The library has cycles of its own, so only look at who refers to the error
        frames = [f for f in gc.get_referrers(error()) if type(f).__name__ == "frame"] if error() else []
        assert [f.f_code.co_name for f in frames if "netra/instrumentation" in f.f_code.co_filename] == []
    finally:
        gc.enable()


def test_model_fails(exporter: Any) -> None:
    with pytest.raises(ConnectionError, match="model is down"):
        _failing_agent().run_sync("hi")

    for name in ("agent.run_sync", "agent.run", "agent.iter"):
        _assert_failed(_spans(exporter)[name], "model is down")


def test_run_stream_fails_to_start(exporter: Any) -> None:
    async def fail(*args: Any) -> Any:
        raise ConnectionError("model is down")
        yield

    with pytest.raises(ConnectionError, match="model is down"):
        asyncio.run(_stream(pydantic_ai.Agent(FunctionModel(stream_function=fail)), []))

    _assert_failed(_spans(exporter)["agent.run_stream"], "model is down")


def test_app_raises_while_streaming(exporter: Any) -> None:
    with pytest.raises(ValueError, match="app bug"):
        asyncio.run(_stream(_agent(), [], ValueError("app bug")))

    _assert_failed(_spans(exporter)["agent.run_stream"], "app bug")


def test_cancelled_run(exporter: Any) -> None:
    async def wait(*args: Any) -> Any:
        await asyncio.sleep(5)

    async def run() -> None:
        await asyncio.wait_for(pydantic_ai.Agent(FunctionModel(wait)).run("hi"), timeout=0.05)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(run())

    span = _spans(exporter)["agent.run"]
    assert span.status.status_code == StatusCode.UNSET
    assert span.attributes["netra.entity.cancelled"] is True


@pytest.mark.parametrize("is_sync", [False, True], ids=["run", "run_sync"])
def test_agent_is_named_after_the_callers_variable(is_sync: bool) -> None:
    async def run() -> Any:
        weather_agent = _agent()
        await weather_agent.run("hi")
        return weather_agent

    def run_sync() -> Any:
        weather_agent = _agent()
        weather_agent.run_sync("hi")
        return weather_agent

    agent = run_sync() if is_sync else asyncio.run(run())

    assert agent.name == "weather_agent"


@pytest.mark.parametrize("is_sync", [True, False])
def test_agent_without_a_variable_stays_unnamed(is_sync: bool) -> None:
    """Pydantic AI must not name it after a variable of Netra's."""
    agents = [_agent()]

    if is_sync:
        agents[0].run_sync("hi")
    else:
        asyncio.run(agents[0].run("hi"))

    assert agents[0].name is None


def test_unreadable_result_does_not_fail_the_run(exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise TypeError("telemetry bug")

    module = "netra.instrumentation.libraries.pydantic_ai.wrappers"
    for name in ("set_node_attributes", "set_pydantic_response_attributes", "set_usage_attributes", "_user_message"):
        monkeypatch.setattr(f"{module}.{name}", fail)

    assert _agent().run_sync("hi").output == "Hello"
    assert {span.status.status_code for span in exporter.get_finished_spans()} == {StatusCode.OK}


def test_content_off(exporter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")

    _agent().run_sync("my question")
    asyncio.run(_stream(_agent(), []))
    with pytest.raises(ValueError, match="app bug"):
        asyncio.run(_stream(_agent(), [], ValueError("app bug")))

    recorded = str([dict(span.attributes) for span in exporter.get_finished_spans()])
    assert PROMPT_TOKENS in recorded
    for content in ("my question", "Hello", "Sunny"):
        assert content not in recorded


def test_uninstrument(instrumentor: Any, exporter: Any) -> None:
    instrumentor._uninstrument()
    agent = _agent()

    assert agent.run_sync("hi").output == "Hello"
    assert asyncio.run(agent.run("hi")).output == "Hello"
    asyncio.run(_stream(agent, []))
    assert exporter.get_finished_spans() == ()
