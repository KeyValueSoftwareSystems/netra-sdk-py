import traceback
from typing import Any, Dict, Optional

from opentelemetry import context as context_api
from opentelemetry.instrumentation.utils import _SUPPRESS_INSTRUMENTATION_KEY
from opentelemetry.semconv_ai import SpanAttributes

from netra.instrumentation.llm_common import record_failure
from netra.instrumentation.message_builder import build_messages, content_text
from netra.instrumentation.span_utils import should_send_prompts
from netra.span_lifecycle import exception_message

# Constants for consistent truncation and limits
MAX_CONTENT_LENGTH = 1000
MAX_ARGS_LENGTH = 500
MAX_ITEMS_TO_PROCESS = 5
MAX_FUNCTIONS_TO_PROCESS = 3

# Conversation role for request parts, which carry a ``part_kind`` rather than a ``role``.
_ROLE_BY_PART_KIND = {
    "system-prompt": "system",
    "user-prompt": "user",
    "tool-return": "tool",
    "retry-prompt": "user",
}


def _safe_set_attribute(span: Any, key: str, value: Any, max_length: Optional[int] = None) -> None:
    """Safely set span attribute with optional truncation and null checks."""
    if not span.is_recording() or value is None:
        return

    str_value = str(value)
    if max_length and len(str_value) > max_length:
        str_value = str_value[:max_length]

    span.set_attribute(key, str_value)


def _set_content_attribute(span: Any, key: str, value: Any, max_length: Optional[int] = None) -> None:
    """Set an attribute that carries caller or model content, only when content tracing is on."""
    if should_send_prompts():
        _safe_set_attribute(span, key, value, max_length)


def _safe_get_attribute(obj: Any, attr_name: str, default: Any = None) -> Any:
    """Safely get attribute from object with default fallback."""
    return getattr(obj, attr_name, default) if hasattr(obj, attr_name) else default


def _handle_span_error(span: Any, exception: BaseException) -> None:
    """Common error handling for spans."""
    record_failure(span, exception)
    if isinstance(exception, Exception):
        _safe_set_attribute(span, "error.type", type(exception).__name__)
        _safe_set_attribute(span, "error.message", exception_message(exception))


def _set_timing_attributes(span: Any, start_time: float, end_time: float) -> None:
    """Set timing attributes on span."""
    duration_ms = (end_time - start_time) * 1000
    _safe_set_attribute(span, "llm.response.duration", duration_ms)


def _user_message(content: Any) -> str:
    """Serialise *content* as a single user message for ``input``."""
    return build_messages([{"role": "user", "content": content_text(content)[:MAX_CONTENT_LENGTH]}])


def _assistant_message(content: Any, finish_reason: Optional[str] = None) -> str:
    """Serialise *content* as a single assistant message for ``output``."""
    entry: Dict[str, Any] = {"role": "assistant", "content": str(content)[:MAX_CONTENT_LENGTH]}
    if finish_reason:
        entry["finish_reason"] = finish_reason
    return build_messages([entry])


def _set_assistant_response_content(span: Any, result: Any, finish_reason: str = "completed") -> None:
    """Set assistant response content as structured output."""
    if not span.is_recording():
        return

    output = _safe_get_attribute(result, "output")
    if output is not None:
        _set_content_attribute(span, "output", _assistant_message(output, finish_reason))


def set_pydantic_request_attributes(
    span: Any,
    kwargs: Dict[str, Any],
    operation_type: str,
    model_name: Optional[str] = None,
    include_model: bool = False,
) -> None:
    """Set request attributes on span for pydantic_ai."""
    if not span.is_recording():
        return

    # Set operation type
    _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_TYPE}", operation_type)

    # Set model only if explicitly requested (for CallToolsNode spans)
    if include_model and model_name:
        _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_MODEL}", model_name)

    # Set temperature and max_tokens if available
    _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_TEMPERATURE}", kwargs.get("temperature"))
    _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_MAX_TOKENS}", kwargs.get("max_tokens"))


def _get_tokens(usage: Any, name: str, old_name: str) -> Any:
    """Return a token count, which releases before 1.0 have under another name."""
    tokens = _safe_get_attribute(usage, name)
    return tokens if tokens is not None else _safe_get_attribute(usage, old_name)


def has_tokens(usage: Any) -> bool:
    prompt_tokens = _get_tokens(usage, "input_tokens", "request_tokens")
    return bool(prompt_tokens or _get_tokens(usage, "output_tokens", "response_tokens"))


def set_usage_attributes(span: Any, usage: Any) -> None:
    """Set the token counts that Netra adds up over a trace.

    The prompt tokens include the cached ones, which Netra's backend prices at their own rates.
    """
    prompt_tokens = _get_tokens(usage, "input_tokens", "request_tokens")
    completion_tokens = _get_tokens(usage, "output_tokens", "response_tokens")
    _safe_set_attribute(span, f"{SpanAttributes.LLM_USAGE_PROMPT_TOKENS}", prompt_tokens)
    _safe_set_attribute(span, f"{SpanAttributes.LLM_USAGE_COMPLETION_TOKENS}", completion_tokens)
    _safe_set_attribute(span, f"{SpanAttributes.LLM_USAGE_TOTAL_TOKENS}", _safe_get_attribute(usage, "total_tokens"))
    cache_read_tokens = _safe_get_attribute(usage, "cache_read_tokens")
    cache_write_tokens = _safe_get_attribute(usage, "cache_write_tokens")
    _safe_set_attribute(span, f"{SpanAttributes.LLM_USAGE_CACHE_READ_INPUT_TOKENS}", cache_read_tokens)
    _safe_set_attribute(span, f"{SpanAttributes.LLM_USAGE_CACHE_CREATION_INPUT_TOKENS}", cache_write_tokens)


def reply_in_traceback(error: BaseException, run_state: Any) -> Any:
    """Return the model reply that *error* kept out of the messages of the run, or None.

    Pydantic AI checks the token limits of a run before it adds a reply to the messages. So when a reply
    exceeds a limit, only the function that raised the error has the reply.
    """
    for frame, _ in traceback.walk_tb(error.__traceback__):
        reply = frame.f_locals.get("response")
        context = frame.f_locals.get("ctx")
        if type(reply).__name__ == "ModelResponse" and _safe_get_attribute(context, "state") is run_state:
            return reply
    return None


def set_pydantic_response_attributes(span: Any, result: Any) -> None:
    """Set response attributes on span for pydantic_ai. The usage is on the spans of the model replies."""
    if not span.is_recording():
        return

    # Set response model if available
    model_name = _safe_get_attribute(result, "model_name")
    _safe_set_attribute(span, f"{SpanAttributes.LLM_RESPONSE_MODEL}", model_name)

    # Set output content if available
    output = _safe_get_attribute(result, "output")
    if output is not None:
        _set_content_attribute(span, "output", _assistant_message(output))


def should_suppress_instrumentation() -> bool:
    """Check if instrumentation should be suppressed"""
    return context_api.get_value(_SUPPRESS_INSTRUMENTATION_KEY) is True


def get_node_span_name(node: Any) -> str:
    """Get appropriate span name for a node type"""
    node_type = type(node).__name__
    if "UserPrompt" in node_type:
        return "pydantic_ai.node.user_prompt"
    elif "ModelRequest" in node_type:
        return "pydantic_ai.node.model_request"
    elif "CallTools" in node_type:
        return "pydantic_ai.node.call_tools"
    elif "End" in node_type:
        return "pydantic_ai.node.end"
    else:
        return f"pydantic_ai.node.{node_type.lower()}"


def set_node_attributes(span: Any, node: Any) -> None:
    """Set attributes on span based on node type and content."""
    if not span.is_recording():
        return

    node_type = type(node).__name__
    _safe_set_attribute(span, "pydantic_ai.node.type", node_type)

    # UserPromptNode attributes
    if "UserPrompt" in node_type:
        _set_user_prompt_node_attributes(span, node)

    # ModelRequestNode attributes
    elif "ModelRequest" in node_type:
        _set_model_request_node_attributes(span, node)

    # CallToolsNode attributes
    elif "CallTools" in node_type:
        _set_call_tools_node_attributes(span, node)

    # End node attributes
    elif "End" in node_type:
        _set_end_node_attributes(span, node)

    # Generic node attributes for any other node types
    else:
        _set_generic_node_attributes(span, node)


def _set_user_prompt_node_attributes(span: Any, node: Any) -> None:
    """Set attributes specific to UserPromptNode."""
    # User prompt content
    user_prompt = _safe_get_attribute(node, "user_prompt")
    if user_prompt:
        _set_content_attribute(span, "input", _user_message(user_prompt))
        _set_content_attribute(span, "pydantic_ai.user_prompt", user_prompt, MAX_CONTENT_LENGTH)

    # Instructions
    instructions = _safe_get_attribute(node, "instructions")
    _set_content_attribute(span, "pydantic_ai.instructions", instructions, MAX_CONTENT_LENGTH)

    # Instructions functions
    instructions_functions = _safe_get_attribute(node, "instructions_functions")
    if instructions_functions:
        _safe_set_attribute(span, "pydantic_ai.instructions_functions_count", len(instructions_functions))
        for i, func in enumerate(instructions_functions[:MAX_FUNCTIONS_TO_PROCESS]):
            func_name = _safe_get_attribute(func, "__name__")
            _safe_set_attribute(span, f"pydantic_ai.instructions_functions.{i}.name", func_name)

    # System prompts
    system_prompts = _safe_get_attribute(node, "system_prompts")
    if system_prompts:
        _safe_set_attribute(span, "pydantic_ai.system_prompts_count", len(system_prompts))
        for i, prompt in enumerate(system_prompts[:MAX_FUNCTIONS_TO_PROCESS]):
            _set_content_attribute(span, f"pydantic_ai.system_prompts.{i}", prompt, MAX_ARGS_LENGTH)

    # System prompt functions
    system_prompt_functions = _safe_get_attribute(node, "system_prompt_functions")
    if system_prompt_functions:
        _safe_set_attribute(span, "pydantic_ai.system_prompt_functions_count", len(system_prompt_functions))

    # System prompt dynamic functions
    system_prompt_dynamic_functions = _safe_get_attribute(node, "system_prompt_dynamic_functions")
    if system_prompt_dynamic_functions:
        _safe_set_attribute(
            span, "pydantic_ai.system_prompt_dynamic_functions_count", len(system_prompt_dynamic_functions)
        )
        for key in list(system_prompt_dynamic_functions.keys())[:MAX_FUNCTIONS_TO_PROCESS]:
            func_type = type(system_prompt_dynamic_functions[key]).__name__
            _safe_set_attribute(span, f"pydantic_ai.system_prompt_dynamic_functions.{key}", func_type)


def _request_part_entry(part: Any, role: Any, content: Any) -> Dict[str, Any]:
    """Build an input message entry for a model request part."""
    part_kind = _safe_get_attribute(part, "part_kind")
    entry: Dict[str, Any] = {
        "role": role or _ROLE_BY_PART_KIND.get(part_kind, "user"),
        "content": content_text(content)[:MAX_CONTENT_LENGTH],
    }
    if part_kind == "tool-return" and (tool_call_id := _safe_get_attribute(part, "tool_call_id")):
        entry["tool_call_id"] = tool_call_id
    return entry


def _set_model_request_node_attributes(span: Any, node: Any) -> None:
    """Set attributes specific to ModelRequestNode."""
    request = _safe_get_attribute(node, "request")
    if not request:
        return

    # Request parts
    parts = _safe_get_attribute(request, "parts")
    if parts:
        _safe_set_attribute(span, "pydantic_ai.request.parts_count", len(parts))
        input_entries = []

        for i, part in enumerate(parts[:MAX_ITEMS_TO_PROCESS]):
            part_type = type(part).__name__
            _safe_set_attribute(span, f"pydantic_ai.request.parts.{i}.type", part_type)

            content = _safe_get_attribute(part, "content")
            if content:
                _set_content_attribute(span, f"pydantic_ai.request.parts.{i}.content", content, MAX_CONTENT_LENGTH)

            role = _safe_get_attribute(part, "role")
            if role:
                _safe_set_attribute(span, f"pydantic_ai.request.parts.{i}.role", role)

            if content:
                input_entries.append(_request_part_entry(part, role, content))

            # Timestamp, tool call information
            _safe_set_attribute(
                span, f"pydantic_ai.request.parts.{i}.timestamp", _safe_get_attribute(part, "timestamp")
            )
            _safe_set_attribute(
                span, f"pydantic_ai.request.parts.{i}.tool_name", _safe_get_attribute(part, "tool_name")
            )
            _safe_set_attribute(
                span, f"pydantic_ai.request.parts.{i}.tool_call_id", _safe_get_attribute(part, "tool_call_id")
            )
            _set_content_attribute(
                span, f"pydantic_ai.request.parts.{i}.args", _safe_get_attribute(part, "args"), MAX_ARGS_LENGTH
            )

        if input_entries:
            _set_content_attribute(span, "input", build_messages(input_entries))

    # Request metadata
    _safe_set_attribute(span, "pydantic_ai.request.model_name", _safe_get_attribute(request, "model_name"))
    _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_TEMPERATURE}", _safe_get_attribute(request, "temperature"))
    _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_MAX_TOKENS}", _safe_get_attribute(request, "max_tokens"))


def set_model_response_attributes(span: Any, response: Any) -> None:
    """Set the attributes of a model reply, except the token counts that Netra adds up over a trace."""
    # Response parts
    parts = _safe_get_attribute(response, "parts")
    if parts:
        _safe_set_attribute(span, "pydantic_ai.response.parts_count", len(parts))
        output_entries = []

        for i, part in enumerate(parts[:MAX_ITEMS_TO_PROCESS]):
            part_type = type(part).__name__
            _safe_set_attribute(span, f"pydantic_ai.response.parts.{i}.type", part_type)

            content = _safe_get_attribute(part, "content")
            if content:
                _set_content_attribute(span, f"pydantic_ai.response.parts.{i}.content", content, MAX_CONTENT_LENGTH)
                output_entries.append({"role": "assistant", "content": content_text(content)[:MAX_CONTENT_LENGTH]})

            # Tool call information
            _safe_set_attribute(
                span, f"pydantic_ai.response.parts.{i}.tool_name", _safe_get_attribute(part, "tool_name")
            )
            _safe_set_attribute(
                span, f"pydantic_ai.response.parts.{i}.tool_call_id", _safe_get_attribute(part, "tool_call_id")
            )
            _set_content_attribute(
                span, f"pydantic_ai.response.parts.{i}.args", _safe_get_attribute(part, "args"), MAX_ARGS_LENGTH
            )

        if output_entries:
            _set_content_attribute(span, "output", build_messages(output_entries))

    # Usage information
    usage = _safe_get_attribute(response, "usage")
    if usage:
        _safe_set_attribute(span, "pydantic_ai.usage.requests", _safe_get_attribute(usage, "requests"))

        _safe_set_attribute(
            span, "pydantic_ai.usage.request_tokens", _get_tokens(usage, "input_tokens", "request_tokens")
        )
        _safe_set_attribute(
            span, "pydantic_ai.usage.response_tokens", _get_tokens(usage, "output_tokens", "response_tokens")
        )
        _safe_set_attribute(span, "pydantic_ai.usage.total_tokens", _safe_get_attribute(usage, "total_tokens"))

        # Additional usage details
        details = _safe_get_attribute(usage, "details")
        if details:
            for key, value in details.items():
                if value is not None:
                    _safe_set_attribute(span, f"pydantic_ai.usage.details.{key}", value)

    # Model information (only for CallToolsNode)
    model_name = _safe_get_attribute(response, "model_name")
    if model_name:
        _safe_set_attribute(span, f"{SpanAttributes.LLM_RESPONSE_MODEL}", model_name)
        _safe_set_attribute(span, f"{SpanAttributes.LLM_REQUEST_MODEL}", model_name)
        _safe_set_attribute(span, "pydantic_ai.response.model_name", model_name)

    # Timestamp
    _safe_set_attribute(span, "pydantic_ai.response.timestamp", _safe_get_attribute(response, "timestamp"))


def _set_call_tools_node_attributes(span: Any, node: Any) -> None:
    """Set attributes specific to CallToolsNode."""
    response = _safe_get_attribute(node, "model_response")
    if not response:
        return

    set_model_response_attributes(span, response)

    # Tool execution results (if available)
    tool_results = _safe_get_attribute(node, "tool_results")
    if tool_results:
        _safe_set_attribute(span, "pydantic_ai.tool_results_count", len(tool_results))
        for i, result in enumerate(tool_results[:MAX_FUNCTIONS_TO_PROCESS]):
            _set_content_attribute(span, f"pydantic_ai.tool_results.{i}", result, MAX_ARGS_LENGTH)


def _set_end_node_attributes(span: Any, node: Any) -> None:
    """Set attributes specific to End node."""
    data = _safe_get_attribute(node, "data")
    if not data:
        return

    # Final output
    output = _safe_get_attribute(data, "output")
    if output is not None:
        _set_content_attribute(span, "output", _assistant_message(output))
        _set_content_attribute(span, "pydantic_ai.final_output", output, MAX_CONTENT_LENGTH)

    # Cost information
    cost = _safe_get_attribute(data, "cost")
    if cost is not None:
        _safe_set_attribute(span, "pydantic_ai.cost", float(cost))

    # Usage summary
    usage = _safe_get_attribute(data, "usage")
    if usage:
        _safe_set_attribute(span, "pydantic_ai.final_usage.total_tokens", _safe_get_attribute(usage, "total_tokens"))
        _safe_set_attribute(
            span, "pydantic_ai.final_usage.request_tokens", _get_tokens(usage, "input_tokens", "request_tokens")
        )
        _safe_set_attribute(
            span, "pydantic_ai.final_usage.response_tokens", _get_tokens(usage, "output_tokens", "response_tokens")
        )

    # Messages history
    messages = _safe_get_attribute(data, "messages")
    if messages:
        _safe_set_attribute(span, "pydantic_ai.messages_count", len(messages))

    # New messages
    new_messages = _safe_get_attribute(data, "new_messages")
    if new_messages:
        _safe_set_attribute(span, "pydantic_ai.new_messages_count", len(new_messages))


def _set_generic_node_attributes(span: Any, node: Any) -> None:
    """Set attributes for any other node types."""
    # Try to extract common attributes that might be available
    for attr_name in ["content", "message", "value", "result"]:
        attr_value = _safe_get_attribute(node, attr_name)
        _set_content_attribute(span, f"pydantic_ai.{attr_name}", attr_value, MAX_CONTENT_LENGTH)
    _safe_set_attribute(span, "pydantic_ai.error", _safe_get_attribute(node, "error"), MAX_CONTENT_LENGTH)
