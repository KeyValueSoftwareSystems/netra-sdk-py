"""Shared call and stream handling for the LLM provider instrumentations.

* :func:`trace_call` and :func:`trace_stream` (and their async versions) run a provider call
  inside a span.
* :class:`LLMStream` and :class:`AsyncLLMStream` wrap a provider's stream so that its span ends
  exactly once with the right outcome, however the stream ends. Providers subclass them and
  implement ``_process_chunk`` and ``_apply_response_attributes``.
* :func:`is_unset_sentinel` and :func:`to_jsonable` make request values safe to record.

Only the provider's own exceptions reach the application. Failures while recording are logged
at DEBUG.
"""

import asyncio
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Iterator, List, Mapping, Optional

from opentelemetry import context as context_api
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer, set_span_in_context
from wrapt import ObjectProxy

from netra.config import Config
from netra.instrumentation.message_builder import (
    RESPONSE_TOOL_CALL_ARGUMENT_KEYS,
    collect_response_output,
    merge_tool_call_deltas,
    order_tool_calls,
    response_part_text,
)
from netra.instrumentation.span_utils import record_span_timing
from netra.netra_logger import get_logger
from netra.span_lifecycle import IterationContext, add_exception_event, exception_message

logger = get_logger(__name__)

TIME_TO_FIRST_TOKEN = "gen_ai.performance.time_to_first_token"
RELATIVE_TIME_TO_FIRST_TOKEN = "gen_ai.performance.relative_time_to_first_token"
LLM_RESPONSE_DURATION = "llm.response.duration"
CANCELLED_ATTRIBUTE = f"{Config.LIBRARY_NAME}.entity.cancelled"

# Class names of the "parameter not provided" values of the SDKs that Stainless generates
# (OpenAI, Groq, Cerebras).
_UNSET_SENTINEL_CLASS_NAMES = frozenset({"NotGiven", "Omit"})

# Highest number of choices recorded for one stream. A server that sends a huge choice index
# would otherwise make the SDK allocate an entry for every index below it.
MAX_STREAM_CHOICES = 128

# Responses API stream events that carry a piece of one output item.
_RESPONSE_TEXT_DELTA_EVENTS = ("response.output_text.delta", "response.refusal.delta")
_RESPONSE_ARGUMENT_DELTA_EVENTS = {
    "response.function_call_arguments.delta": "function_call",
    "response.custom_tool_call_input.delta": "custom_tool_call",
}
_RESPONSE_ITEM_EVENTS = ("response.output_item.added", "response.output_item.done")


class ProviderError(Exception):
    """A failure the provider reported in its answer, instead of by raising."""


class ProviderCancelled(ProviderError):
    """The provider reported in its answer that the call was cancelled."""


# Request values


def is_unset_sentinel(value: Any) -> bool:
    """Return True if ``value`` is an SDK sentinel meaning "parameter not provided"."""
    return type(value).__name__ in _UNSET_SENTINEL_CLASS_NAMES


def to_jsonable(value: Any) -> Any:
    """Convert a request parameter into something ``json.dumps(..., default=str)`` can encode.

    Returns ``None`` for ``None`` and unset sentinels, so that callers can skip the attribute.
    Unset entries of a dict and ``None`` fields of a model are left out.
    """
    if value is None or is_unset_sentinel(value):
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)
    if isinstance(value, dict):
        return {key: item for key, item in value.items() if not is_unset_sentinel(item)}
    return value


# Outcomes and calls


def _is_early_stop(exc: BaseException) -> bool:
    """Return True for an exception that stops a call without it having failed."""
    if isinstance(exc, SystemExit):
        return exc.code in (0, None)
    return isinstance(exc, (asyncio.CancelledError, GeneratorExit, ProviderCancelled))


def record_failure(span: Span, exc: BaseException) -> None:
    """Record the exception that ended a call, before its span ends.

    Follows the decorators: ``asyncio.CancelledError`` and ``GeneratorExit`` mark the span
    cancelled, a successful ``SystemExit`` is no failure, and everything else sets ERROR
    status and adds an ``exception`` event.
    """
    try:
        if _is_early_stop(exc):
            if not isinstance(exc, SystemExit):
                span.set_attribute(CANCELLED_ATTRIBUTE, True)
            return
        message = exception_message(exc)
        add_exception_event(span, exc, message)
        span.set_status(Status(StatusCode.ERROR, message))
    except Exception:
        logger.debug("Failed to record an exception on a span", exc_info=True)


def record_safely(record: Callable[..., object], *args: Any) -> None:
    """Run code that only records telemetry, logging its failures instead of raising them."""
    try:
        record(*args)
    except Exception:
        logger.debug("Failed to record span attributes", exc_info=True)


def record_ok(span: Span) -> None:
    """Set OK status."""
    record_safely(span.set_status, Status(StatusCode.OK))


def _record_success(span: Span, response: Any, record_response: Callable[[Span, Any], None]) -> None:
    """Record a returned response. ``record_response`` raises ``ProviderError`` when it reports a failure."""
    try:
        record_response(span, response)
    except ProviderError as e:
        record_failure(span, e)
        return
    except Exception:
        logger.debug("Failed to record span attributes", exc_info=True)
    record_ok(span)


def trace_call(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    call: Callable[[], Any],
    record_request: Callable[[Span], None],
    record_response: Callable[[Span, Any], None],
    kind: SpanKind = SpanKind.CLIENT,
) -> Any:
    """Run ``call`` inside a span and return its result."""
    with tracer.start_as_current_span(
        span_name, kind=kind, attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as span:
        record_safely(record_request, span)
        try:
            response = call()
        except BaseException as e:
            record_failure(span, e)
            raise
        _record_success(span, response, record_response)
        return response


async def atrace_call(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    call: Callable[[], Awaitable[Any]],
    record_request: Callable[[Span], None],
    record_response: Callable[[Span, Any], None],
    kind: SpanKind = SpanKind.CLIENT,
) -> Any:
    """Async version of :func:`trace_call`."""
    with tracer.start_as_current_span(
        span_name, kind=kind, attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as span:
        record_safely(record_request, span)
        try:
            response = await call()
        except BaseException as e:
            record_failure(span, e)
            raise
        _record_success(span, response, record_response)
        return response


def trace_stream(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    call: Callable[[], Any],
    record_request: Callable[[Span], None],
    record_response: Callable[[Span, Any], None],
    wrap: Callable[[Span, Any], Any],
) -> Any:
    """Run a call that returns a stream, and return the stream wrapped so that it ends the span.

    Args:
        tracer: The tracer to start the span from.
        span_name: The name of the span.
        attributes: The attributes the span starts with.
        call: Makes the provider call.
        record_request: Records the request on the span.
        record_response: Records the response, when the provider answers without a stream.
        wrap: Wraps the provider's stream, given the span and the stream.
    """
    span = tracer.start_span(span_name, kind=SpanKind.CLIENT, attributes=attributes)
    record_safely(record_request, span)
    token = context_api.attach(set_span_in_context(span))
    try:
        response = call()
    except BaseException as e:
        _end_failed_span(span, e)
        raise
    finally:
        context_api.detach(token)
    return _wrap_stream(span, response, record_response, wrap)


async def atrace_stream(
    tracer: Tracer,
    span_name: str,
    attributes: Mapping[str, Any],
    call: Callable[[], Awaitable[Any]],
    record_request: Callable[[Span], None],
    record_response: Callable[[Span, Any], None],
    wrap: Callable[[Span, Any], Any],
) -> Any:
    """Async version of :func:`trace_stream`."""
    span = tracer.start_span(span_name, kind=SpanKind.CLIENT, attributes=attributes)
    record_safely(record_request, span)
    token = context_api.attach(set_span_in_context(span))
    try:
        response = await call()
    except BaseException as e:
        _end_failed_span(span, e)
        raise
    finally:
        context_api.detach(token)
    return _wrap_stream(span, response, record_response, wrap)


def _end_failed_span(span: Span, exc: BaseException) -> None:
    record_failure(span, exc)
    span.end()


def _wrap_stream(
    span: Span, response: Any, record_response: Callable[[Span, Any], None], wrap: Callable[[Span, Any], Any]
) -> Any:
    """Wrap ``response``, or end the span now if it isn't a stream.

    ``with_raw_response`` and ``with_streaming_response`` return the HTTP response, and the
    application may never read a stream from it.
    """
    if hasattr(response, "__next__") or hasattr(response, "__anext__"):
        try:
            return wrap(span, response)
        except Exception:
            logger.debug("Failed to wrap a stream; returning it as it is", exc_info=True)
            record_ok(span)
    else:
        _record_success(span, response, record_response)
    span.end()
    return response


# Streams


def _choice_index(value: Any) -> int:
    """Return the choice index of a chunk, taking a missing or malformed one as 0."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


class BaseLLMStream(ObjectProxy):  # type: ignore[misc]
    """What the sync and async stream wrappers share: collecting chunks and ending the span.

    How the stream ends decides the outcome:

    * read to the end, or stopped after the reply was complete: OK
    * an exception, or a failure the provider reported in the stream: ERROR
    * closed, dropped or cancelled earlier: no status, marked cancelled

    What was received is recorded in every case. A stream that is simply dropped ends its span
    in ``__del__``, which may run on any thread.

    State is kept under wrapt's ``_self_`` prefix, so that it stays on this object instead of
    being written to the provider's.
    """

    _netra_stream_wrapper = True

    # Overridden by the providers that record their duration elsewhere, and no event for each chunk.
    _duration_attribute: Optional[str] = LLM_RESPONSE_DURATION
    _chunk_event: Optional[str] = "llm.content.completion.chunk"

    def __init__(self, span: Span, response: Any, request_kwargs: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(response)
        self._self_span = span
        self._self_context = IterationContext(set_span_in_context(span))
        self._self_request_kwargs = request_kwargs if isinstance(request_kwargs, dict) else {}
        self._self_complete_response: Dict[str, Any] = {"choices": [], "model": ""}
        self._self_response_items: Dict[int, Dict[str, Any]] = {}
        self._self_response_deltas: Dict[int, List[str]] = {}
        self._self_reply_complete = False
        self._self_provider_error: Optional[ProviderError] = None
        self._self_first_content_recorded = False
        self._self_netra_output: Optional[str] = None
        self._self_app_attributes: Dict[str, Any] = {}
        # Emptied by whoever ends the span: ``pop`` is atomic, so two threads can't both end it.
        self._self_open_span = [span]

    # Applications can use the stream like the provider's own object

    def __copy__(self) -> "BaseLLMStream":
        """Return the same object: copies of a stream read from the same source, which has one span."""
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        try:
            super().__setattr__(name, value)
        except AttributeError:
            # The provider returned a generator, which takes no attributes
            self._self_app_attributes[name] = value

    def __delattr__(self, name: str) -> None:
        if name in self._self_app_attributes:
            del self._self_app_attributes[name]
        else:
            super().__delattr__(name)

    def __getattr__(self, name: str) -> Any:
        # Only called for what isn't found otherwise. Without the check, a lookup before
        # ``__init__`` has run would call itself.
        if name != "_self_app_attributes" and name in self._self_app_attributes:
            return self._self_app_attributes[name]
        return super().__getattr__(name)

    # ``stream_utils`` reads ``_netra_output``, and takes ``None`` as "not finished yet".
    @property
    def _netra_output(self) -> Optional[str]:
        return self._self_netra_output

    @property
    def _span(self) -> Span:
        return self._self_span

    @property
    def _complete_response(self) -> Dict[str, Any]:
        return self._self_complete_response

    # For providers to implement

    def _process_chunk(self, chunk: Any) -> None:
        """Collect one chunk."""

    def _apply_response_attributes(self) -> None:
        """Record what was collected on the span."""

    def _output_text(self) -> str:
        """Return the text of the reply, recorded as the output of the trace on request."""
        messages = [choice.get("message") or {} for choice in self._self_complete_response["choices"]]
        return "".join(message.get("content") or "" for message in messages)

    # Collecting chunks

    def _record_first_token(self) -> None:
        if self._self_first_content_recorded:
            return
        self._self_first_content_recorded = True
        now = time.time()
        record_span_timing(self._self_span, TIME_TO_FIRST_TOKEN, now, record_event_timestamp=True)
        record_span_timing(self._self_span, RELATIVE_TIME_TO_FIRST_TOKEN, now, use_root_span=True)

    def _choice(self, index: int) -> Optional[Dict[str, Any]]:
        """Return the collected choice ``index``, adding it if needed, or ``None`` when it is out of range."""
        if not 0 <= index < MAX_STREAM_CHOICES:
            return None
        choices = self._self_complete_response["choices"]
        while len(choices) <= index:
            is_chat = "messages" in self._self_request_kwargs
            new_choice: Dict[str, Any] = {"message": {"role": "assistant", "content": ""}} if is_chat else {"text": ""}
            choices.append(new_choice)
        choice: Dict[str, Any] = choices[index]
        return choice

    def _accumulate_chat_chunk(self, chunk: Dict[str, Any]) -> None:
        """Collect a Chat Completions or Completions chunk."""
        if chunk.get("model"):
            self._self_complete_response["model"] = chunk["model"]
        if chunk.get("usage") and isinstance(chunk["usage"], dict):
            self._self_complete_response["usage"] = chunk["usage"]

        choices = chunk.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if isinstance(choice, dict):
                self._accumulate_choice(choice)

    def _accumulate_choice(self, choice: Dict[str, Any]) -> None:
        """Collect one choice of a chunk."""
        collected = self._choice(_choice_index(choice.get("index")))
        if collected is None:
            return
        delta = choice.get("delta")
        delta = delta if isinstance(delta, dict) else {}
        if content := delta.get("content") or choice.get("text"):
            self._record_first_token()
            message = collected.setdefault("message", {"role": "assistant", "content": ""})
            message["content"] += str(content)
        if delta.get("tool_calls"):
            message = collected.setdefault("message", {"role": "assistant", "content": ""})
            merge_tool_call_deltas(message, delta["tool_calls"])
        if choice.get("finish_reason"):
            collected["finish_reason"] = choice["finish_reason"]
            self._self_reply_complete = True

    def _accumulate_response_event(self, event: Dict[str, Any]) -> None:
        """Collect a Responses API stream event."""
        if event.get("delta"):
            self._record_first_token()
        event_type = getattr(event.get("type"), "value", event.get("type"))  # LiteLLM uses an enum
        if event_type == "error":
            self._fail(event)
        elif isinstance(response := event.get("response"), dict):
            self._accumulate_response(response)
        elif isinstance(index := event.get("output_index"), int):
            self._accumulate_response_item(index, event_type, event)

    def _accumulate_response(self, response: Dict[str, Any]) -> None:
        """Collect the response object that the first and last events of a Responses API stream carry."""
        if response.get("model"):
            self._self_complete_response["model"] = response["model"]
        status = response.get("status")
        if status not in ("completed", "incomplete", "failed"):
            return
        self._self_reply_complete = True
        collect_response_output(self._self_complete_response, response)
        self._self_complete_response["usage"] = response.get("usage") or {}
        if self._self_complete_response["choices"] or self._self_complete_response.get("output"):
            self._self_response_items.clear()
            self._self_response_deltas.clear()
        if status == "failed":
            self._fail(response.get("error") or {})

    def _accumulate_response_item(self, index: int, event_type: Any, event: Dict[str, Any]) -> None:
        """Collect a piece of an output item, for a stream that ends before the event with the whole reply."""
        item = event.get("item")
        if event_type in _RESPONSE_ITEM_EVENTS and isinstance(item, dict):
            # The other items are not recorded, and can be large, such as generated images
            if item.get("type") == "message" or item.get("type") in RESPONSE_TOOL_CALL_ARGUMENT_KEYS:
                self._self_response_items[index] = dict(item)
                self._self_response_deltas.pop(index, None)
            return
        item_type = "message" if event_type in _RESPONSE_TEXT_DELTA_EVENTS else None
        item_type = item_type or _RESPONSE_ARGUMENT_DELTA_EVENTS.get(event_type)
        if item_type is not None:
            self._self_response_items.setdefault(index, {"type": item_type})
            self._self_response_deltas.setdefault(index, []).append(str(event.get("delta") or ""))

    def _collected_response_items(self) -> List[Dict[str, Any]]:
        """Return the output items, with the pieces that were streamed for them."""
        items = {index: dict(item) for index, item in sorted(self._self_response_items.items())}
        for index, deltas in self._self_response_deltas.items():
            item, text = items[index], "".join(deltas)
            if item.get("type") == "message":
                text = "".join(response_part_text(part) for part in item.get("content") or []) + text
                item["content"] = [{"type": "output_text", "text": text}]
            else:
                key = RESPONSE_TOOL_CALL_ARGUMENT_KEYS.get(item.get("type") or "", "arguments")
                item[key] = (item.get(key) or "") + text
        return list(items.values())

    def _fail(self, error: Dict[str, Any]) -> None:
        """Remember a failure the provider reported in the stream."""
        details = [str(error[key]) for key in ("code", "message") if error.get(key)]
        self._self_provider_error = ProviderError(": ".join(details) or "The provider reported an error")

    # Ending the span

    def _handle_chunk(self, chunk: Any) -> None:
        try:
            self._process_chunk(chunk)
            if self._chunk_event is not None:
                self._self_span.add_event(self._chunk_event)
        except Exception:
            logger.debug("Failed to process a stream chunk", exc_info=True)

    def _finalize_span(self, exc: Optional[BaseException] = None, read_to_end: bool = False) -> None:
        """End the span. Only the first call has an effect.

        Args:
            exc: The exception that ended the stream, if any.
            read_to_end: Whether the provider's stream ran out.
        """
        try:
            span = self._self_open_span.pop()
        except IndexError:
            return
        try:
            with self._self_context.captured():
                record_safely(self._record_reply)
                self._record_outcome(span, exc, read_to_end)
        except Exception:
            logger.debug("Failed to finish a stream span", exc_info=True)
        finally:
            span.end()

    def _record_reply(self) -> None:
        """Record what was received."""
        self._self_netra_output = ""
        if self._duration_attribute is not None:
            record_span_timing(self._self_span, self._duration_attribute)
        reply = self._self_complete_response
        order_tool_calls(reply["choices"])
        if self._self_response_items and not reply["choices"] and not reply.get("output"):
            collect_response_output(reply, {"output": self._collected_response_items()})
        try:
            self._apply_response_attributes()
        finally:
            self._self_netra_output = self._output_text()

    def _record_outcome(self, span: Span, exc: Optional[BaseException], read_to_end: bool) -> None:
        if self._self_provider_error is not None:
            exc = self._self_provider_error
        if exc is not None and not _is_early_stop(exc):
            record_failure(span, exc)
        elif (read_to_end and exc is None) or self._self_reply_complete:
            record_ok(span)
        else:
            span.set_attribute(CANCELLED_ATTRIBUTE, True)

    def _finalize(self) -> None:
        """End the span of a stream its reader stopped reading. Called by ``stream_utils``."""
        self._finalize_span()

    def __del__(self) -> None:
        try:
            self._finalize_span()
        except Exception:
            pass


class LLMStream(BaseLLMStream):
    """Wrapper for a provider's sync stream."""

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        try:
            with self._self_context.active():
                chunk = self.__wrapped__.__next__()
        except StopIteration:
            self._finalize_span(read_to_end=True)
            raise
        except BaseException as e:
            self._finalize_span(e)
            raise
        self._handle_chunk(chunk)
        return chunk

    def __enter__(self) -> "LLMStream":
        if hasattr(self.__wrapped__, "__enter__"):
            self.__wrapped__.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            if hasattr(self.__wrapped__, "__exit__"):
                return self.__wrapped__.__exit__(exc_type, exc_val, exc_tb)
            return None
        finally:
            self._finalize_span(exc_val)

    def close(self) -> None:
        """Close the stream and end its span."""
        self._finalize_span()
        close = getattr(self.__wrapped__, "close", None)
        if callable(close):
            close()


class AsyncLLMStream(BaseLLMStream):
    """Wrapper for a provider's async stream."""

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        try:
            with self._self_context.active():
                chunk = await self.__wrapped__.__anext__()
        except StopAsyncIteration:
            self._finalize_span(read_to_end=True)
            raise
        except BaseException as e:
            self._finalize_span(e)
            raise
        self._handle_chunk(chunk)
        return chunk

    async def __aenter__(self) -> "AsyncLLMStream":
        if hasattr(self.__wrapped__, "__aenter__"):
            await self.__wrapped__.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            if hasattr(self.__wrapped__, "__aexit__"):
                return await self.__wrapped__.__aexit__(exc_type, exc_val, exc_tb)
            return None
        finally:
            self._finalize_span(exc_val)

    async def aclose(self) -> None:
        """Close the stream and end its span."""
        self._finalize_span()
        close = getattr(self.__wrapped__, "aclose", None) or getattr(self.__wrapped__, "close", None)
        if not callable(close):
            return
        result = close()
        if hasattr(result, "__await__"):
            await result

    async def close(self) -> None:
        """Same as :meth:`aclose`: the SDKs name it ``close``."""
        await self.aclose()
