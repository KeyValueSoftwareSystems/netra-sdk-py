import inspect
import time
from types import FrameType
from typing import Any, AsyncIterator, Callable, Dict, Optional

from opentelemetry import context as context_api
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import Span, SpanKind, Tracer, set_span_in_context

from netra.instrumentation.libraries.pydantic_ai.utils import (
    MAX_ARGS_LENGTH,
    _assistant_message,
    _handle_span_error,
    _safe_get_attribute,
    _safe_set_attribute,
    _set_assistant_response_content,
    _set_content_attribute,
    _set_timing_attributes,
    _user_message,
    get_node_span_name,
    reply_in_traceback,
    set_model_response_attributes,
    set_node_attributes,
    set_pydantic_request_attributes,
    set_pydantic_response_attributes,
    set_usage_attributes,
    should_suppress_instrumentation,
)
from netra.instrumentation.llm_common import record_ok, record_safely
from netra.netra_logger import get_logger

logger = get_logger(__name__)


# The context entry with the ``InstrumentedStreamedRunResult`` that is being entered
_STREAM_KEY = context_api.create_key("netra-pydantic-ai-stream")


def _infer_agent_name(agent: Any, wrapper_frame: Optional[FrameType], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Name an unnamed agent after the caller's variable, as Pydantic AI does itself.

    Pydantic AI looks at the variables of its caller, which is this module. So it is asked to
    look from the frame of the wrapper, whose caller is the application, and not again later.

    Returns:
        The keyword arguments to call the library with.
    """
    infer_name = getattr(agent, "_infer_name", None)
    if infer_name is None or not kwargs.get("infer_name", True):
        return kwargs
    if agent.name is None:
        record_safely(infer_name, wrapper_frame)
    return {**kwargs, "infer_name": False}


class InstrumentedAgentRun:
    """Wrapper for AgentRun that creates spans for each node iteration.

    The tokens of each model reply are recorded once, with the model that sent it: on the span of the
    node that handles the reply, or on a span of its own when no such node is seen. That is the case for a
    reply that Pydantic AI rejects and asks for again, for the last reply of a failed run, and for
    ``run_stream``, which does not show its nodes.
    """

    def __init__(
        self,
        agent_run: Any,
        tracer: Tracer,
        parent_span: Any,
        stream: Optional["InstrumentedStreamedRunResult"] = None,
    ) -> None:
        self._agent_run = agent_run
        self._tracer = tracer
        self._parent_span = parent_span  # Keep reference to parent span
        self._stream = stream  # The ``run_stream`` call that this iteration belongs to
        self._context = set_span_in_context(parent_span)
        self._recorded_step = 0
        self._passed_in_message: Any = None  # May be a reply of an earlier run
        record_safely(self._skip_passed_in_messages)

    async def __aenter__(self) -> "InstrumentedAgentRun":
        # Enter the original agent run context
        await self._agent_run.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        # Exit the original agent run context
        return await self._agent_run.__aexit__(exc_type, exc_val, exc_tb)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._instrumented_iter()

    async def _instrumented_iter(self) -> AsyncIterator[Any]:
        """Async iterator that creates spans for each node"""
        async for node in self._agent_run:
            # Create span for this node as child of parent span
            span_name = get_node_span_name(node)
            with self._tracer.start_as_current_span(
                span_name,
                context=self._context,
                kind=SpanKind.INTERNAL,
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                try:
                    self._set_node_attributes(span, node)
                    record_ok(span)
                    yield node
                except Exception as e:
                    _handle_span_error(span, e)
                    raise

    def _set_node_attributes(self, span: Span, node: Any) -> None:
        record_safely(self._record_new_reply, span, node)
        record_safely(set_node_attributes, span, node)

        # For End nodes, also set assistant message on parent span
        if "End" in type(node).__name__:
            record_safely(self._set_assistant_message_on_parent, node)

    def _skip_passed_in_messages(self) -> None:
        state = self._agent_run.ctx.state
        self._recorded_step = state.run_step
        self._passed_in_message = state.message_history[-1] if state.message_history else None

    def _record_new_reply(self, node_span: Optional[Span] = None, node: Any = None) -> None:
        """Record the reply to the last model request, unless that is already done.

        Each request is a step of the run, and its reply is the last message until the next request.
        """
        state = self._agent_run.ctx.state
        if state.run_step == self._recorded_step or not state.message_history:
            return
        reply = state.message_history[-1]
        if type(reply).__name__ != "ModelResponse" or reply is self._passed_in_message:
            return
        self._recorded_step = state.run_step
        if node_span is not None and _safe_get_attribute(node, "model_response") is reply:
            set_usage_attributes(node_span, _safe_get_attribute(reply, "usage"))
        else:
            self._record_reply(reply)

    def record_last_reply(self, error: Optional[BaseException] = None) -> None:
        """Record a reply that is left at the end of the run, if there is one."""
        if self._stream is not None and self._stream.result is not None:
            self._record_streamed_reply(self._stream.result)
            return
        self._record_new_reply()
        state = self._agent_run.ctx.state
        if error is not None and state.run_step != self._recorded_step:
            reply = reply_in_traceback(error, state)
            if reply is not None:
                self._recorded_step = state.run_step
                self._record_reply(reply)

    def _record_streamed_reply(self, result: Any) -> None:
        """Record the reply that ``run_stream`` gave to the application, once it is complete."""
        response = _safe_get_attribute(result, "_stream_response")
        if response is None:
            self._record_new_reply()  # The run ended without streaming an answer
            return
        step = self._agent_run.ctx.state.run_step
        if step != self._recorded_step:
            self._recorded_step = step
            self._record_reply(response.response if hasattr(response, "response") else response.get())

    def _record_reply(self, reply: Any) -> None:
        span = self._tracer.start_span("pydantic_ai.model_response", context=self._context, kind=SpanKind.INTERNAL)
        record_safely(set_model_response_attributes, span, reply)
        record_safely(set_usage_attributes, span, _safe_get_attribute(reply, "usage"))
        record_ok(span)
        span.end()

    def _record_node(self, node: Any) -> None:
        """Record a node with a span that is never current."""
        span = self._tracer.start_span(get_node_span_name(node), context=self._context, kind=SpanKind.INTERNAL)
        self._set_node_attributes(span, node)
        record_ok(span)
        span.end()

    def _set_assistant_message_on_parent(self, node: Any) -> None:
        """Set assistant message from End node on the parent span"""
        if not self._parent_span or not self._parent_span.is_recording():
            return

        data = _safe_get_attribute(node, "data")
        if not data:
            return

        output = _safe_get_attribute(data, "output")
        if output is not None:
            _set_content_attribute(self._parent_span, "output", _assistant_message(output, "completed"))

    async def next(self, node: Any = None) -> Any:
        """Manual iteration with instrumentation"""
        if hasattr(self._agent_run, "next"):
            if self._stream is not None and self._stream.result is not None:
                # Pydantic AI ends the run after the application has read the whole reply. The context
                # managers may never be left: ``run_stream_sync`` does not in 1.x.
                record_safely(self.record_last_reply)
            next_node = await self._agent_run.next(node)
            # Create span for the returned node
            if next_node:
                self._record_node(next_node)
            return next_node
        else:
            raise AttributeError("AgentRun does not have a 'next' method")

    @property
    def result(self) -> Any:
        """Access to the final result"""
        return getattr(self._agent_run, "result", None)

    @property
    def ctx(self) -> Any:
        """Access to the context"""
        # ``run_stream`` reads this before each step, and that is all it shows of its steps.
        record_safely(self._record_new_reply)
        return getattr(self._agent_run, "ctx", None)

    def __getattr__(self, name: str) -> Any:
        """Delegate other attributes to the wrapped AgentRun"""
        return getattr(self._agent_run, name)


def _record_run_request(span: Span, args: Any, kwargs: Dict[str, Any], operation_type: str) -> None:
    set_pydantic_request_attributes(span, kwargs, operation_type)
    user_prompt = args[0] if args else kwargs.get("user_prompt", "")
    if user_prompt:
        _set_content_attribute(span, "input", _user_message(user_prompt))


def _record_run_result(span: Span, result: Any, start_time: float) -> None:
    _set_timing_attributes(span, start_time, time.time())
    record_safely(set_pydantic_response_attributes, span, result)
    record_safely(_set_assistant_response_content, span, result, "completed")


def agent_run_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for Agent.run method."""

    def wrapper(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:  # type: ignore[type-arg]
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        kwargs = _infer_agent_name(instance, inspect.currentframe(), kwargs)

        async def async_wrapper() -> Any:
            # Use start_as_current_span for async non-streaming operations
            with tracer.start_as_current_span(
                "pydantic_ai.agent.run",
                kind=SpanKind.CLIENT,
                attributes={"llm.request.type": "agent.run"},
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                record_safely(_record_run_request, span, args, kwargs, "agent.run")
                start_time = time.time()
                try:
                    result = await wrapped(*args, **kwargs)
                except BaseException as e:
                    _handle_span_error(span, e)
                    raise

                record_safely(_record_run_result, span, result, start_time)
                record_ok(span)
                return result

        return async_wrapper()

    return wrapper


def agent_run_sync_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for Agent.run_sync method. It calls Agent.run."""

    def wrapper(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:  # type: ignore[type-arg]
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        kwargs = _infer_agent_name(instance, inspect.currentframe(), kwargs)

        with tracer.start_as_current_span(
            "pydantic_ai.agent.run_sync",
            kind=SpanKind.CLIENT,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            record_safely(_record_run_request, span, args, kwargs, "agent.run_sync")
            start_time = time.time()
            try:
                result = wrapped(*args, **kwargs)
            except BaseException as e:
                _handle_span_error(span, e)
                raise
            record_safely(_record_run_result, span, result, start_time)
            record_ok(span)
            return result

    return wrapper


class InstrumentedAgentRunContext:
    """Context manager that keeps the parent span active during iteration"""

    def __init__(self, agent_run: Any, tracer: Tracer, args: Any, kwargs: Dict[str, Any]) -> None:
        self._agent_run = agent_run
        self._tracer = tracer
        self._args = args
        self._kwargs = kwargs
        self._span: Any = None
        self._entered_run: Any = None
        self._context_token: Any = None

    async def __aenter__(self) -> InstrumentedAgentRun:
        stream: Any = context_api.get_value(_STREAM_KEY)
        if stream is not None and not stream.start_iterating():
            stream = None
        start_time = time.time()
        # Not current yet: the library may open its own context first
        self._span = self._tracer.start_span("pydantic_ai.agent.iter", kind=SpanKind.CLIENT)
        try:
            agent_run = await self._agent_run.__aenter__()
        except BaseException as e:
            _handle_span_error(self._span, e)
            self._span.end()
            raise
        record_safely(_set_timing_attributes, self._span, start_time, time.time())
        record_safely(_record_run_request, self._span, self._args, self._kwargs, "agent.iter")

        # Make the span current, so that the spans of the nodes and of the model calls are its children.
        # An agent that one of this agent's tools runs is not part of this run.
        context = context_api.set_value(_STREAM_KEY, None, set_span_in_context(self._span))
        self._context_token = context_api.attach(context)
        entered_run = InstrumentedAgentRun(agent_run, self._tracer, self._span, stream)
        self._entered_run = entered_run
        return entered_run

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        record_safely(self._entered_run.record_last_reply, exc_val)
        error = exc_val
        try:
            # Exit the original agent run context
            return await self._agent_run.__aexit__(exc_type, exc_val, exc_tb)
        except BaseException as e:
            error = e
            raise
        finally:
            if error is None:
                record_ok(self._span)
            else:
                _handle_span_error(self._span, error)
            context_api.detach(self._context_token)
            self._span.end()
            error = exc_val = None  # The traceback of the error has this frame, which would keep both in memory


def agent_iter_wrapper(tracer: Tracer) -> Callable[..., Any]:
    """Wrapper for Agent.iter method."""

    def wrapper(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:  # type: ignore[type-arg]
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        return InstrumentedAgentRunContext(wrapped(*args, **kwargs), tracer, args, kwargs)

    return wrapper


class InstrumentedStreamedRunResult:
    """The context manager that ``run_stream`` returns, with a span for as long as it is entered.

    Entering it gives the library's own result. The span stays current until the context manager
    is left, because the library itself restores contexts that it captured while entering.
    """

    def __init__(self, streamed_result: Any, tracer: Tracer, args: Any, kwargs: Dict[str, Any]) -> None:
        self._streamed_result = streamed_result
        self.result: Any = None  # The library's result, once entered
        self._is_iterating = False
        self._tracer = tracer
        self._args = args
        self._kwargs = kwargs
        self._span: Any = None
        self._context_token: Any = None
        self._start_time = 0.0

    def start_iterating(self) -> bool:
        """Return whether the caller is the iteration of this run, which is the first one to ask."""
        is_first, self._is_iterating = not self._is_iterating, True
        return is_first

    async def __aenter__(self) -> Any:
        self._start_time = time.time()
        self._span = self._tracer.start_span(
            "pydantic_ai.agent.run_stream", kind=SpanKind.CLIENT, attributes={"llm.request.type": "agent.run_stream"}
        )
        record_safely(_record_run_request, self._span, self._args, self._kwargs, "agent.run_stream")
        self._context_token = context_api.attach(
            context_api.set_value(_STREAM_KEY, self, set_span_in_context(self._span))
        )
        try:
            self.result = await self._streamed_result.__aenter__()
        except BaseException as e:
            self._end(e)
            raise
        return self.result

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        error = exc_val
        try:
            return await self._streamed_result.__aexit__(exc_type, exc_val, exc_tb)
        except BaseException as e:
            error = e
            raise
        finally:
            self._end(error)
            error = exc_val = None  # The traceback of the error has this frame, which would keep both in memory

    def _end(self, error: Optional[BaseException]) -> None:
        context_api.detach(self._context_token)
        record_safely(_set_timing_attributes, self._span, self._start_time, time.time())
        if error is None:
            record_ok(self._span)
        else:
            _handle_span_error(self._span, error)
        self._span.end()

    def __getattr__(self, name: str) -> Any:
        """Delegate other attributes to the library's context manager"""
        return getattr(self._streamed_result, name)


def agent_run_stream_wrapper(tracer: Tracer) -> Callable:  # type: ignore[type-arg]
    """Wrapper for Agent.run_stream method."""

    def wrapper(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:  # type: ignore[type-arg]
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)
        kwargs = _infer_agent_name(instance, inspect.currentframe(), kwargs)
        return InstrumentedStreamedRunResult(wrapped(*args, **kwargs), tracer, args, kwargs)

    return wrapper


def tool_function_wrapper(tracer: Tracer) -> Callable:  # type: ignore[type-arg]
    """Wrapper for tool function calls."""

    def wrapper(wrapped: Callable, instance: Any, args: tuple, kwargs: dict) -> Any:  # type: ignore[type-arg]
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        function_name = getattr(wrapped, "__name__", "unknown_tool")

        # Create span for tool execution
        with tracer.start_as_current_span(
            f"pydantic_ai.tool.{function_name}",
            kind=SpanKind.INTERNAL,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                # Set span attributes
                _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_TYPE}", "tool.call")
                _safe_set_attribute(span, "tool.name", function_name)

                # Add function arguments (be careful with sensitive data)
                if args:
                    _set_content_attribute(span, "tool.args", str(args), MAX_ARGS_LENGTH)
                if kwargs:
                    _set_content_attribute(span, "tool.kwargs", str(kwargs), MAX_ARGS_LENGTH)

                # Execute the original method
                start_time = time.time()
                result = wrapped(*args, **kwargs)
                end_time = time.time()

                # Set result attributes
                _set_content_attribute(span, "tool.result", str(result), MAX_ARGS_LENGTH)
                _set_timing_attributes(span, start_time, end_time)

                # Set comprehensive response attributes if result has pydantic_ai structure
                if hasattr(result, "usage") or hasattr(result, "output"):
                    set_pydantic_response_attributes(span, result)

                record_ok(span)
                return result

            except Exception as e:
                _handle_span_error(span, e)
                raise

    return wrapper
