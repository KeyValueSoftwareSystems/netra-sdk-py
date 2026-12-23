"""
Shared builders for structured ``input``/``output`` span attributes.
Output format: ``[{"role": "…", "content": "…"}, …]``
"""

import json
from typing import Any, Dict, List, Optional, Sequence

from netra.config import get_attribute_max_len, get_conversation_max_len
from netra.instrumentation.capture.bounded_capture import TRUNCATION_ELLIPSIS, TRUNCATION_MARKER_KEY
from netra.netra_logger import get_logger

logger = get_logger(__name__)

# ``json.dumps`` default item separator, counted when fitting entries to a budget.
_ITEM_SEPARATOR_LEN = len(", ")

# Max re-measure rounds when shortening contents to fit.
_MAX_FIT_ROUNDS = 8

# A data URL's header (``data:<mime>;base64,``) is short; only this many leading
# characters are scanned for its comma so a large non-data-URL string is not walked.
_MAX_DATA_URL_HEADER_LEN = 256


def model_as_dict(obj: Any) -> Dict[str, Any]:
    """Convert an SDK model object to a plain dict."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        result = obj.model_dump()
        return result if isinstance(result, dict) else {}
    if hasattr(obj, "to_dict"):
        result = obj.to_dict()
        return result if isinstance(result, dict) else {}
    return {}


def to_json(value: Any) -> str:
    """Serialise *value* to JSON, encoding SDK model objects as dicts and anything else as text."""
    return json.dumps(value, default=lambda obj: model_as_dict(obj) or str(obj))


def data_url_placeholder(value: str) -> Optional[str]:
    """Return a short placeholder if ``value`` is a base64 data URL, else None.

    ``data:image/png;base64,...`` becomes ``[image]``; any other media type
    (e.g. an inline PDF in ``file_data``) becomes ``[file]``.
    """
    if not value.startswith("data:"):
        return None
    header_end = value.find(",", 0, _MAX_DATA_URL_HEADER_LEN)
    if header_end == -1 or not value[:header_end].endswith(";base64"):
        return None
    return "[image]" if value.startswith("data:image/") else "[file]"


def _without_input_audio_data(key: Any, value: Any) -> Any:
    """Return an OpenAI ``input_audio`` part with its base64 ``data`` replaced by ``[audio]``.

    Audio parts carry raw base64 rather than a data URL, so :func:`data_url_placeholder` can't spot them.
    """
    if key == "input_audio" and isinstance(value, dict) and isinstance(value.get("data"), str):
        return {**value, "data": "[audio]"}
    return value


class CharBudget:
    """Characters of string content one copy may still keep, shared across the whole walk."""

    __slots__ = ("remaining",)

    def __init__(self, remaining: int) -> None:
        self.remaining = remaining

    def take(self, text: str) -> str:
        """Return as much of ``text`` as the budget still allows, and charge it."""
        kept = text[: max(self.remaining, 0)]
        self.remaining -= len(kept)
        return kept


def without_inline_data(value: Any, budget: Optional[CharBudget] = None) -> Any:
    """Copy ``value`` with every base64 data URL replaced by a short placeholder.

    Image and file content parts usually carry their bytes as base64 data URLs;
    serialising those in full only for the attribute length limit to cut them
    leaves unreadable base64 on the span. The raw base64 ``data`` of an OpenAI
    ``input_audio`` part becomes ``[audio]`` the same way. When a ``budget`` is given, all the
    strings in the copy together keep at most that many characters, and list
    items past the point it runs out are left out, so serialising the copy
    never encodes more text than the attribute could hold, however the content
    is split into parts. The caller's objects are never mutated.
    """
    if isinstance(value, str):
        if placeholder := data_url_placeholder(value):
            if budget is not None:
                budget.remaining -= len(placeholder)
            return placeholder
        return value if budget is None else budget.take(value)
    if isinstance(value, dict):
        return {key: without_inline_data(_without_input_audio_data(key, item), budget) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        copy: List[Any] = []
        for item in value:
            if budget is not None and budget.remaining <= 0:
                break
            copy.append(without_inline_data(item, budget))
        return copy
    if as_dict := model_as_dict(value):
        return without_inline_data(as_dict, budget)
    return value


def content_text(content: Any) -> str:
    """Return message content as text: a string as-is, anything else (e.g. a list of content parts) as JSON.

    Base64 data URLs in structured content (inline images and files) become ``[image]`` / ``[file]``,
    and inline ``input_audio`` data becomes ``[audio]``.
    """
    return content if isinstance(content, str) else to_json(without_inline_data(content))


def build_messages(entries: Sequence[Any]) -> str:
    """Serialise message entries to a JSON array that fits the attribute length limit.

    Over the limit, long contents are shortened and marked truncated; when that isn't
    enough, the oldest entries are dropped. The result is always valid JSON.
    """
    capped = [cap_message_content(entry) for entry in entries]
    serialised = to_json(capped)
    max_len = get_attribute_max_len()
    if len(serialised) <= max_len:
        return serialised
    return _fit_all(capped, max_len)


def _string_content(entry: Any) -> Optional[str]:
    """Return an entry's ``content`` if it is a string, else ``None``."""
    content = entry.get("content") if isinstance(entry, dict) else None
    return content if isinstance(content, str) else None


def _content_text(entry: Any) -> Optional[str]:
    """Return an entry's ``content`` as text that can be shortened, or ``None`` when it has none."""
    if not isinstance(entry, dict) or entry.get("content") is None:
        return None
    content = entry["content"]
    return content if isinstance(content, str) else to_json(content)


def _with_truncated_content(entry: Dict[str, Any], content: str) -> Dict[str, Any]:
    """Copy *entry* with *content* plus the ellipsis, marked as truncated."""
    return {**entry, "content": content + TRUNCATION_ELLIPSIS, TRUNCATION_MARKER_KEY: True}


def cap_message_content(entry: Any) -> Any:
    """Cap an entry's string ``content`` at the conversation content limit, marking it truncated.

    Returns the entry unchanged when it has no string content or already fits.
    """
    content = _string_content(entry)
    limit = get_conversation_max_len()
    if content is None or len(content) <= limit:
        return entry
    return _with_truncated_content(entry, content[: max(limit - len(TRUNCATION_ELLIPSIS), 0)])


def _fit_all(entries: List[Any], max_len: int) -> str:
    """Shorten contents so *entries* fit in *max_len*, keeping each entry in its position.

    When even empty contents don't fit, the oldest entries are dropped until the rest take at most
    half of *max_len*, leaving the other half for their shortened contents.
    """
    texts = [_content_text(entry) for entry in entries]
    skeleton = [entry if text is None else _with_truncated_content(entry, "") for entry, text in zip(entries, texts)]
    if len(to_json(skeleton)) > max_len:
        keep = _trailing_fit_count(skeleton, max_len // 2)
        logger.debug("Kept the last %d of %d message(s) to fit the attribute length limit", keep, len(entries))
        if not keep:
            return "[]"
        entries, texts, skeleton = entries[-keep:], texts[-keep:], skeleton[-keep:]
    sizes = [0 if text is None else len(to_json(text)) - len('""') for text in texts]
    budget = max_len - len(to_json(skeleton))
    for _ in range(_MAX_FIT_ROUNDS):
        if budget <= 0:
            break
        limits = _fair_shares(sizes, budget)
        fitted = [_shorten(entry, text, size, limit) for entry, text, size, limit in zip(entries, texts, sizes, limits)]
        serialised = to_json(fitted)
        overflow = len(serialised) - max_len
        if overflow <= 0:
            return serialised
        budget -= overflow
    return to_json(skeleton)


def _fair_shares(sizes: List[int], budget: int) -> List[int]:
    """Split *budget* across *sizes*; sizes under an equal share stay whole."""
    limits = [0] * len(sizes)
    remaining = budget
    left = sum(1 for size in sizes if size)
    for index in sorted(range(len(sizes)), key=sizes.__getitem__):
        if not sizes[index]:
            continue
        limits[index] = min(sizes[index], remaining // left)
        remaining -= limits[index]
        left -= 1
    return limits


def _shorten(entry: Any, text: Optional[str], size: int, limit: int) -> Any:
    """Cut *entry*'s content to at most *limit* serialised characters."""
    if text is None or limit >= size:
        return entry
    return _with_truncated_content(entry, text[: _fitting_prefix_len(text, limit)])


def _fitting_prefix_len(text: str, limit: int) -> int:
    """Return the length of the longest prefix of *text* whose JSON-escaped form takes at most *limit* characters.

    Escaping widens characters unevenly (a non-ASCII character takes six), so the cut is searched for rather
    than scaled from the escaped size.
    """
    low, high = 0, min(len(text), limit)
    while low < high:
        mid = (low + high + 1) // 2
        if len(to_json(text[:mid])) - len('""') <= limit:
            low = mid
        else:
            high = mid - 1
    return low


def _trailing_fit_count(entries: List[Any], max_len: int) -> int:
    """Count how many entries from the end of *entries* fit in a JSON array of *max_len* characters."""
    budget = max_len - len("[]")
    count = 0
    for entry in reversed(entries):
        budget -= len(to_json(entry)) + (_ITEM_SEPARATOR_LEN if count else 0)
        if budget < 0:
            break
        count += 1
    return count


def _extract_tool_call(tc: Any) -> Dict[str, Any]:
    """Extract a tool-call into a ``{role, content}`` entry, preserving ``tool_call_id``."""
    if isinstance(tc, dict):
        func = tc.get("function", {})
        name = func.get("name", "") if isinstance(func, dict) else ""
        arguments = func.get("arguments", "") if isinstance(func, dict) else ""
        tc_id = tc.get("id")
    else:
        func = getattr(tc, "function", None)
        if func is None:
            return {}
        name = getattr(func, "name", "") or ""
        arguments = getattr(func, "arguments", "") or ""
        tc_id = getattr(tc, "id", None)

    return tool_call_entry(name, arguments, tc_id)


def tool_call_entry(name: Any, arguments: Any, call_id: Any = None) -> Dict[str, Any]:
    """Build the entry for one tool call: ``content`` holds ``{name, arguments}``, ``tool_call_id`` the call id."""
    entry: Dict[str, Any] = {"role": "assistant", "content": to_json({"name": name, "arguments": arguments})}
    if call_id:
        entry["tool_call_id"] = call_id
    return entry


def tool_result_entry(result: Any, call_id: Any = None) -> Dict[str, Any]:
    """Build the entry for one tool result, linked to its call by ``tool_call_id``."""
    entry: Dict[str, Any] = {"role": "tool", "content": content_text(result)}
    if call_id:
        entry["tool_call_id"] = call_id
    return entry


# Span attributes for the reply's finish reason, the same keys the JS SDK writes.
FINISH_REASON_ATTRIBUTES = ("llm.response.finish_reason", "gen_ai.response.finish_reason")

# Responses API tool-call item types, mapped to the key holding the call's arguments.
RESPONSE_TOOL_CALL_ARGUMENT_KEYS: Dict[str, str] = {"function_call": "arguments", "custom_tool_call": "input"}
RESPONSE_TOOL_OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output")


def set_finish_reason(span: Any, choices: Any) -> None:
    """Record the first choice's finish reason on the span.

    It is recorded whether or not content is traced, and also when the reply is empty
    (``length``, ``content_filter``) and so has no output entry to carry it.
    """
    if not isinstance(choices, (list, tuple)) or not choices:
        return
    choice = choices[0]
    reason = choice.get("finish_reason") if isinstance(choice, dict) else getattr(choice, "finish_reason", None)
    if reason:
        reason = getattr(reason, "value", reason)
        for attribute in FINISH_REASON_ATTRIBUTES:
            span.set_attribute(attribute, str(reason))


def set_incomplete_reason(span: Any, response_dict: Dict[str, Any]) -> None:
    """Record why a Responses API reply is incomplete (``incomplete_details.reason``) as its finish reason."""
    details = response_dict.get("incomplete_details")
    if isinstance(details, dict) and (reason := details.get("reason")):
        for attribute in FINISH_REASON_ATTRIBUTES:
            span.set_attribute(attribute, str(reason))


def response_part_text(part: Any) -> str:
    """Return the text of a Responses API message content part; a refusal part gives its refusal message."""
    if not isinstance(part, dict):
        return ""
    text = part.get("refusal" if part.get("type") == "refusal" else "text")
    return text if isinstance(text, str) else ""


def collect_response_output(complete_response: Dict[str, Any], response: Dict[str, Any]) -> None:
    """Copy a finished streamed Responses API reply into *complete_response*.

    Tool-call items are kept as ``output`` items, the text of a message item becomes the
    assistant message in ``choices``, and items without content (e.g. reasoning) are skipped.
    """
    for item in response.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") in RESPONSE_TOOL_CALL_ARGUMENT_KEYS:
            complete_response.setdefault("output", []).append(item)
        elif content := item.get("content"):
            text = "".join(response_part_text(part) for part in content)
            complete_response["choices"] = [{"message": {"role": "assistant", "content": text}}]
    if response.get("incomplete_details"):
        complete_response["incomplete_details"] = response["incomplete_details"]


def tool_call_entries(tool_calls: Any) -> List[Dict[str, Any]]:
    """Build one entry per OpenAI-style tool call (``{id, function: {name, arguments}}``)."""
    return [entry for entry in map(_extract_tool_call, tool_calls or []) if entry]


def merge_tool_call_deltas(message: Dict[str, Any], tool_call_deltas: Any) -> None:
    """Merge streamed OpenAI-style tool-call fragments into ``message["tool_calls"]``, keyed by call index.

    A call's ``id`` comes from the fragment that carries it; its ``function.name`` and
    ``function.arguments`` are joined across fragments. A fragment with a new id starts a new
    call, since providers that stream whole calls (Mistral) may repeat an index. Calls are keyed
    by ``(index, n)``; call :func:`order_tool_calls` when the stream ends to turn them into a list.
    """
    calls = message.setdefault("tool_calls", {})
    for delta in tool_call_deltas or []:
        if not isinstance(delta, dict):
            delta = model_as_dict(delta)
            if not delta:
                continue
        index = delta.get("index") or 0
        key = max((key for key in calls if key[0] == index), default=None)
        call_id = delta.get("id")
        if key is None or (call_id and calls[key]["id"] and calls[key]["id"] != call_id):
            key = (index, 0 if key is None else key[1] + 1)
            calls[key] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        if call_id:
            calls[key]["id"] = call_id
        if func := delta.get("function"):
            arguments = func.get("arguments")
            calls[key]["function"]["name"] += func.get("name") or ""
            calls[key]["function"]["arguments"] += (
                arguments if isinstance(arguments, str) else "" if arguments is None else to_json(arguments)
            )


def ordered_tool_calls(calls: Dict[Any, Any]) -> List[Any]:
    """Return the calls merged by :func:`merge_tool_call_deltas` as a list, in index order."""
    return [calls[key] for key in sorted(calls)]


def order_tool_calls(choices: Any) -> None:
    """Replace each choice's index-keyed ``message.tool_calls`` (see :func:`merge_tool_call_deltas`) with a list."""
    for choice in choices or []:
        message = choice.get("message", {})
        if isinstance(message.get("tool_calls"), dict):
            message["tool_calls"] = ordered_tool_calls(message["tool_calls"])


def build_chat_input(messages: Any) -> Optional[str]:
    """Build input JSON from OpenAI Chat Completions messages.

    Compatible with OpenAI, LiteLLM, Groq, Cerebras, MistralAI.
    Returns ``None`` when there are no messages to record.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return None

    entries: List[Dict[str, Any]] = []

    for message in messages:
        if not isinstance(message, dict):
            message = model_as_dict(message)
        if not message:
            continue

        role = message.get("role", "user")

        if content := message.get("content"):
            entry: Dict[str, Any] = {"role": role, "content": content_text(content)}
            if role == "tool" and message.get("tool_call_id"):
                entry["tool_call_id"] = message["tool_call_id"]
            entries.append(entry)

        for tc in message.get("tool_calls") or []:
            entry = _extract_tool_call(tc)
            if entry:
                entries.append(entry)

    return build_messages(entries) if entries else None


def build_response_api_input(kwargs: Dict[str, Any]) -> Optional[str]:
    """Build input JSON from OpenAI Responses API kwargs.

    Returns ``None`` when there are no messages to record.
    """
    entries: List[Dict[str, Any]] = []

    if instructions := kwargs.get("instructions"):
        entries.append({"role": "system", "content": instructions})

    input_data = kwargs.get("input")
    if isinstance(input_data, str):
        entries.append({"role": "user", "content": input_data})
    elif isinstance(input_data, list) and input_data:
        for message in input_data:
            # ``input_list += response.output`` adds the SDK's own output items.
            if not isinstance(message, dict):
                message = model_as_dict(message)
            if not message:
                continue

            msg_type = message.get("type", "")

            if msg_type in RESPONSE_TOOL_CALL_ARGUMENT_KEYS:
                name = message.get("name", "")
                arguments = message.get(RESPONSE_TOOL_CALL_ARGUMENT_KEYS[msg_type], "")
                if name or arguments:
                    entries.append(tool_call_entry(name, arguments, message.get("call_id")))
            elif msg_type in RESPONSE_TOOL_OUTPUT_TYPES:
                if output_val := message.get("output"):
                    entries.append(tool_result_entry(output_val, message.get("call_id")))
            elif msg_type in ("reasoning", "reasoning_summary"):
                continue
            else:
                role = message.get("role", "user")
                content = message.get("content")
                if content:
                    entries.append({"role": role, "content": content_text(content)})

    return build_messages(entries) if entries else None


def build_completion_output(response_dict: Any) -> Optional[str]:
    """Build output JSON from an OpenAI-compatible response dict.

    Handles Responses API (output_text, output[]) and Chat Completions
    API (choices[].message, choices[].delta, choices[].text).
    Returns ``None`` when the response carries no output messages.
    """
    if not isinstance(response_dict, dict):
        return None

    entries: List[Dict[str, Any]] = []

    # Responses API
    if output_text := response_dict.get("output_text"):
        entries.append({"role": "assistant", "content": output_text})

    if output := response_dict.get("output"):
        for element in output:
            if not isinstance(element, dict):
                continue
            if (element_type := element.get("type")) in RESPONSE_TOOL_CALL_ARGUMENT_KEYS:
                arguments = element.get(RESPONSE_TOOL_CALL_ARGUMENT_KEYS[element_type], "")
                entries.append(tool_call_entry(element.get("name", ""), arguments, element.get("call_id")))
            elif content := element.get("content"):
                for chunk in content:
                    if part_text := response_part_text(chunk):
                        entries.append({"role": "assistant", "content": part_text})

    # Chat Completions / legacy Completions API
    if choices := response_dict.get("choices"):
        for choice in choices:
            if not isinstance(choice, dict):
                continue

            choice_entries: List[Dict[str, Any]] = []
            message = choice.get("message") or choice.get("delta")
            if isinstance(message, dict):
                if content := message.get("content"):
                    choice_entries.append({"role": message.get("role", "assistant"), "content": content_text(content)})
                elif refusal := message.get("refusal"):
                    choice_entries.append({"role": message.get("role", "assistant"), "content": str(refusal)})
                for tc in message.get("tool_calls") or []:
                    tc_entry = _extract_tool_call(tc)
                    if tc_entry:
                        choice_entries.append(tc_entry)
            elif text := choice.get("text"):
                choice_entries.append({"role": "assistant", "content": text})

            # finish_reason belongs to the choice; record it on the choice's last entry.
            if choice_entries and (finish_reason := choice.get("finish_reason")):
                choice_entries[-1]["finish_reason"] = finish_reason
            entries.extend(choice_entries)

    return build_messages(entries) if entries else None
