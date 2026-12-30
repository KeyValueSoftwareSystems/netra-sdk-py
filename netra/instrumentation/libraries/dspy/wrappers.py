from contextvars import ContextVar
from copy import copy, deepcopy
from typing import Any, Callable, Dict, Mapping, Set, Tuple

from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv_ai import SpanAttributes
from opentelemetry.trace import Span, SpanKind, Tracer
from wrapt import BoundFunctionWrapper, FunctionWrapper

from netra.instrumentation.libraries.dspy.utils import (
    SPAN_KIND_CHAIN,
    SPAN_KIND_EMBEDDING,
    SPAN_KIND_LLM,
    SPAN_KIND_RETRIEVER,
    bind_arguments,
    convert_to_dict,
    extract_llm_input_messages,
    extract_llm_output_messages,
    extract_usage_info,
    get_input_value_from_method,
    get_llm_invocation_parameters,
    get_llm_model_name,
    get_predict_span_name,
    prediction_to_output_dict,
    safe_json_dumps,
    should_suppress_instrumentation,
    text_or_type_name,
)
from netra.instrumentation.llm_common import atrace_call, trace_call
from netra.instrumentation.span_utils import should_send_prompts


class CopyableBoundFunctionWrapper(BoundFunctionWrapper):  # type: ignore
    """
    A bound function wrapper that can be copied and deep-copied.
    This allows DSPy classes to be copied when they use lm.copy().

    Reference: https://github.com/GrahamDumpleton/wrapt/issues/86#issuecomment-426161271
    """

    def __copy__(self) -> "CopyableBoundFunctionWrapper":
        return CopyableBoundFunctionWrapper(copy(self.__wrapped__), self._self_instance, self._self_wrapper)

    def __deepcopy__(self, memo: dict[int, Any] | None) -> "CopyableBoundFunctionWrapper":
        return CopyableBoundFunctionWrapper(
            deepcopy(self.__wrapped__, memo),
            self._self_instance,
            self._self_wrapper,
        )


class CopyableFunctionWrapper(FunctionWrapper):  # type: ignore
    """
    A function wrapper that can be copied and deep-copied.
    This is essential for DSPy's lm.copy() functionality.

    Reference: https://wrapt.readthedocs.io/en/master/wrappers.html#custom-function-wrappers
    """

    __bound_function_wrapper__ = CopyableBoundFunctionWrapper

    def __copy__(self) -> "CopyableFunctionWrapper":
        return CopyableFunctionWrapper(copy(self.__wrapped__), self._self_wrapper)

    def __deepcopy__(self, memo: dict[int, Any] | None) -> "CopyableFunctionWrapper":
        return CopyableFunctionWrapper(deepcopy(self.__wrapped__, memo), self._self_wrapper)


# Context variable to track which module instances are currently being instrumented
# This prevents duplicate spans from DSPy's internal decorator chains
_instrumenting_modules: ContextVar[Set[int]] = ContextVar("_instrumenting_modules", default=set())


def _set_input(span: Span, value: str, mime_type: str = "application/json") -> None:
    span.set_attribute("gen_ai.request.input", value)
    span.set_attribute("gen_ai.request.input.mime_type", mime_type)


def _set_output(span: Span, value: Any) -> None:
    span.set_attribute("gen_ai.response.output", safe_json_dumps(convert_to_dict(value)))
    span.set_attribute("gen_ai.response.output.mime_type", "application/json")


def _record_output(span: Span, response: Any) -> None:
    if should_send_prompts():
        _set_output(span, response)


def _lm_attributes(operation: str) -> Dict[str, Any]:
    return {
        SpanAttributes.LLM_SYSTEM: "dspy",
        "gen_ai.operation.name": operation,
        "dspy.span_kind": SPAN_KIND_LLM,
        SpanAttributes.LLM_REQUEST_TYPE: "chat",
    }


def _record_lm_request(
    span: Span, wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Mapping[str, Any]
) -> None:
    if model_name := get_llm_model_name(instance):
        span.set_attribute(SpanAttributes.LLM_REQUEST_MODEL, model_name)

    invocation_params = get_llm_invocation_parameters(instance, kwargs)
    if invocation_params:
        span.set_attribute(SpanAttributes.LLM_HEADERS, safe_json_dumps(invocation_params))

        # Extract temperature and max_tokens if present
        if (temp := invocation_params.get("temperature")) is not None:
            span.set_attribute(SpanAttributes.LLM_REQUEST_TEMPERATURE, temp)
        if (max_tokens := invocation_params.get("max_tokens")) is not None:
            span.set_attribute(SpanAttributes.LLM_REQUEST_MAX_TOKENS, max_tokens)

    arguments = bind_arguments(wrapped, *args, **kwargs)
    for key, value in extract_llm_input_messages(arguments):
        span.set_attribute(key, value)
    if should_send_prompts():
        span.set_attribute("gen_ai.request.input", safe_json_dumps(convert_to_dict(arguments)))


def _record_lm_response(span: Span, response: Any) -> None:
    for key, value in extract_usage_info(response):
        span.set_attribute(key, value)

    response_dict = convert_to_dict(response)
    if isinstance(response_dict, dict) and (resp_model := response_dict.get("model")):
        span.set_attribute(SpanAttributes.LLM_RESPONSE_MODEL, resp_model)

    for key, value in extract_llm_output_messages(response):
        span.set_attribute(key, value)
    if should_send_prompts():
        span.set_attribute("gen_ai.response.output", safe_json_dumps(response_dict))


class LMCallWrapper:
    """
    Wrapper for LM.__call__ method - the primary sync interface for DSPy LM calls.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        return trace_call(
            self._tracer,
            f"DSPy.{instance.__class__.__name__}.__call__",
            _lm_attributes("call"),
            lambda: wrapped(*args, **kwargs),
            lambda span: _record_lm_request(span, wrapped, instance, args, kwargs),
            _record_lm_response,
        )


class LMAsyncCallWrapper:
    """
    Wrapper for LM.acall method - async interface for DSPy LM calls.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        return await atrace_call(
            self._tracer,
            f"DSPy.{instance.__class__.__name__}.acall",
            _lm_attributes("acall"),
            lambda: wrapped(*args, **kwargs),
            lambda span: _record_lm_request(span, wrapped, instance, args, kwargs),
            _record_lm_response,
        )


class PredictForwardWrapper:
    """
    Wrapper for Predict.forward method - creates chain spans for predictions.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        # Handle Predict subclasses to avoid duplicate spans
        try:
            from dspy import Predict

            cls = instance.__class__
            is_instance_of_predict_subclass = isinstance(instance, Predict) and cls is not Predict
            has_overridden_forward_method = getattr(cls, "forward", None) is not getattr(Predict, "forward", None)
            wrapped_method_is_base_class_forward_method = wrapped.__qualname__ == Predict.forward.__qualname__
            if (
                is_instance_of_predict_subclass
                and has_overridden_forward_method
                and wrapped_method_is_base_class_forward_method
            ):
                return wrapped(*args, **kwargs)
        except ImportError:
            pass

        def record_request(span: Span) -> None:
            if should_send_prompts():
                _set_input(span, get_input_value_from_method(wrapped, *args, **kwargs))

        def record_response(span: Span, prediction: Any) -> None:
            if should_send_prompts():
                signature = kwargs.get("signature", getattr(instance, "signature", None))
                _set_output(span, prediction_to_output_dict(prediction, signature) if signature else prediction)

        return trace_call(
            self._tracer,
            get_predict_span_name(instance),
            {"dspy.span_kind": SPAN_KIND_CHAIN, "dspy.operation": "predict"},
            lambda: wrapped(*args, **kwargs),
            record_request,
            record_response,
            kind=SpanKind.INTERNAL,
        )


def _record_module_request(
    span: Span, wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Mapping[str, Any]
) -> None:
    if not should_send_prompts():
        return
    forward_method = getattr(instance.__class__, "forward", None)
    if forward_method:
        _set_input(span, get_input_value_from_method(forward_method, *args, **kwargs))
    else:
        _set_input(span, safe_json_dumps(bind_arguments(wrapped, *args, **kwargs)))


class ModuleForwardWrapper:
    """
    Wrapper for Module.__call__ - instruments user-defined DSPy modules.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        # Re-entry detection: Skip if we're already instrumenting this instance
        # This prevents duplicate spans from DSPy's internal decorator chains
        instance_id = id(instance)
        instrumenting = _instrumenting_modules.get()

        if instance_id in instrumenting:
            # Already instrumenting this instance, skip to avoid duplicate span
            return wrapped(*args, **kwargs)

        # Mark this instance as being instrumented
        new_instrumenting = instrumenting.copy()
        new_instrumenting.add(instance_id)
        token = _instrumenting_modules.set(new_instrumenting)

        try:
            return trace_call(
                self._tracer,
                f"DSPy.{instance.__class__.__name__}.forward",
                {"dspy.span_kind": SPAN_KIND_CHAIN, "dspy.operation": "module"},
                lambda: wrapped(*args, **kwargs),
                lambda span: _record_module_request(span, wrapped, instance, args, kwargs),
                _record_output,
                kind=SpanKind.INTERNAL,
            )
        finally:
            # Clean up: remove this instance from the tracking set
            _instrumenting_modules.reset(token)


class ModuleAsyncCallWrapper:
    """
    Wrapper for Module.acall - instruments async calls on user-defined DSPy modules.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    async def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        # Re-entry detection: Skip if we're already instrumenting this instance
        # This prevents duplicate spans from DSPy's internal decorator chains
        instance_id = id(instance)
        instrumenting = _instrumenting_modules.get()

        if instance_id in instrumenting:
            # Already instrumenting this instance, skip to avoid duplicate span
            return await wrapped(*args, **kwargs)

        # Mark this instance as being instrumented
        new_instrumenting = instrumenting.copy()
        new_instrumenting.add(instance_id)
        token = _instrumenting_modules.set(new_instrumenting)

        try:
            return await atrace_call(
                self._tracer,
                f"DSPy.{instance.__class__.__name__}.acall",
                {"dspy.span_kind": SPAN_KIND_CHAIN, "dspy.operation": "module_async"},
                lambda: wrapped(*args, **kwargs),
                lambda span: _record_module_request(span, wrapped, instance, args, kwargs),
                _record_output,
                kind=SpanKind.INTERNAL,
            )
        finally:
            # Clean up: remove this instance from the tracking set
            _instrumenting_modules.reset(token)


class RetrieverForwardWrapper:
    """
    Wrapper for Retrieve.forward - instruments retrieval operations.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        def record_request(span: Span) -> None:
            if should_send_prompts():
                _set_input(span, get_input_value_from_method(wrapped, *args, **kwargs))

        def record_response(span: Span, prediction: Any) -> None:
            if not should_send_prompts():
                return
            _set_output(span, prediction)

            # Extract documents from prediction
            if isinstance(prediction, dict) and (passages := prediction.get("passages")):
                for i, passage_text in enumerate(passages):
                    span.set_attribute(f"retrieval.documents.{i}.content", text_or_type_name(passage_text))

        return trace_call(
            self._tracer,
            f"DSPy.{instance.__class__.__name__}.forward",
            {"dspy.span_kind": SPAN_KIND_RETRIEVER, "dspy.operation": "retrieve"},
            lambda: wrapped(*args, **kwargs),
            record_request,
            record_response,
        )


class EmbedderCallWrapper:
    """
    Wrapper for Embedder.__call__ - instruments embedding operations.
    """

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        def record_request(span: Span) -> None:
            # Set model name
            if model_name := getattr(instance, "name", None):
                span.set_attribute("gen_ai.request.model", str(model_name))

            # Set input texts
            if should_send_prompts():
                input_texts = bind_arguments(wrapped, *args, **kwargs).get("texts") or (args[0] if args else [])
                _set_input(span, safe_json_dumps(input_texts), "text/plain")
                if isinstance(input_texts, list):
                    for i, text in enumerate(input_texts):
                        span.set_attribute(f"gen_ai.embeddings.{i}.text", text_or_type_name(text))

        def record_response(span: Span, response: Any) -> None:
            # Set embedding outputs (vectors)
            if isinstance(response, list):
                for i, embedding in enumerate(response):
                    if hasattr(embedding, "tolist"):
                        span.set_attribute(f"gen_ai.embeddings.{i}.vector", str(embedding.tolist()))
            _record_output(span, response)

        return trace_call(
            self._tracer,
            f"DSPy.{instance.__class__.__name__}.__call__",
            {"dspy.span_kind": SPAN_KIND_EMBEDDING, "dspy.operation": "embedding"},
            lambda: wrapped(*args, **kwargs),
            record_request,
            record_response,
        )


class ModuleForwardSyncWrapper:
    """Wrapper for dspy.Module.forward() to trace direct forward() calls."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self, wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        """Intercepts Module.forward() calls."""
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        # Re-entry detection: Skip if we're already instrumenting this instance
        # This prevents duplicate spans from DSPy's internal decorator chains
        instance_id = id(instance)
        instrumenting = _instrumenting_modules.get()

        if instance_id in instrumenting:
            # Already instrumenting this instance, skip to avoid duplicate span
            return wrapped(*args, **kwargs)

        # Mark this instance as being instrumented
        new_instrumenting = instrumenting.copy()
        new_instrumenting.add(instance_id)
        token = _instrumenting_modules.set(new_instrumenting)

        # Get the module class name (e.g., "UpperModule", "ReAct", "ChainOfThought")
        module_class_name = instance.__class__.__name__

        def call() -> Any:
            # Call the actual forward method with suppression to avoid duplicate spans
            suppression = context_api.attach(context_api.set_value(_SUPPRESS_INSTRUMENTATION_KEY, True))
            try:
                return wrapped(*args, **kwargs)
            finally:
                context_api.detach(suppression)

        def record_request(span: Span) -> None:
            if should_send_prompts() and (args or kwargs):
                _set_input(span, safe_json_dumps(convert_to_dict({"args": args, "kwargs": kwargs})))

        def record_response(span: Span, response: Any) -> None:
            if response is not None:
                _record_output(span, response)

        try:
            return trace_call(
                self._tracer,
                f"DSPy.{module_class_name}.forward",
                {
                    "dspy.span_kind": SPAN_KIND_CHAIN,
                    "dspy.operation": "forward",
                    "dspy.module_type": module_class_name,
                },
                call,
                record_request,
                record_response,
                kind=SpanKind.INTERNAL,
            )
        finally:
            # Clean up: remove this instance from the tracking set
            _instrumenting_modules.reset(token)


def _tool_name(instance: Any) -> str:
    return getattr(instance, "name", "unknown_tool")


def _tool_attributes(instance: Any, operation: str) -> Dict[str, Any]:
    return {
        "dspy.span_kind": "tool",
        "dspy.operation": operation,
        "dspy.tool.name": _tool_name(instance),
        "dspy.tool.description": getattr(instance, "desc", None) or "",
    }


def _record_tool_request(span: Span, kwargs: Mapping[str, Any]) -> None:
    if should_send_prompts() and kwargs:
        _set_input(span, safe_json_dumps(convert_to_dict(kwargs)))


def _record_tool_response(span: Span, response: Any) -> None:
    if response is not None:
        _record_output(span, response)


class ToolCallWrapper:
    """Wrapper for dspy.Tool.__call__() to trace synchronous tool execution."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    def __call__(
        self, wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        """Intercepts Tool.__call__() calls."""
        if should_suppress_instrumentation():
            return wrapped(*args, **kwargs)

        return trace_call(
            self._tracer,
            f"DSPy.Tool.{_tool_name(instance)}",
            _tool_attributes(instance, "tool_call"),
            lambda: wrapped(*args, **kwargs),
            lambda span: _record_tool_request(span, kwargs),
            _record_tool_response,
            kind=SpanKind.INTERNAL,
        )


class ToolAsyncCallWrapper:
    """Wrapper for dspy.Tool.acall() to trace asynchronous tool execution."""

    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer

    async def __call__(
        self, wrapped: Callable[..., Any], instance: Any, args: Tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> Any:
        """Intercepts Tool.acall() calls."""
        if should_suppress_instrumentation():
            return await wrapped(*args, **kwargs)

        return await atrace_call(
            self._tracer,
            f"DSPy.Tool.{_tool_name(instance)}",
            _tool_attributes(instance, "tool_acall"),
            lambda: wrapped(*args, **kwargs),
            lambda span: _record_tool_request(span, kwargs),
            _record_tool_response,
            kind=SpanKind.INTERNAL,
        )
