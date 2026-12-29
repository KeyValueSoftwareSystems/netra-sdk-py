import atexit
import threading
from contextlib import contextmanager
from typing import AbstractSet, Any, Dict, Generator, List, Optional

from opentelemetry import context as context_api
from opentelemetry import metrics as otel_metrics
from opentelemetry import trace

from netra.config import Config, set_active_config
from netra.dashboard import Dashboard
from netra.evaluation import Evaluation
from netra.instrumentation import init_instrumentations
from netra.instrumentation.instruments import (
    DEFAULT_INSTRUMENTS,
    DEFAULT_INSTRUMENTS_FOR_ROOT,
    NetraInstruments,
)
from netra.logging_utils import configure_package_logging
from netra.meter import MetricsSetup
from netra.meter import get_meter as _get_meter
from netra.models import Models
from netra.netra_logger import NoticeLevel, get_logger
from netra.prompts import Prompts
from netra.session_manager import ConversationType, SessionManager
from netra.simulation import Simulation
from netra.span_wrapper import ActionModel, SpanType, SpanWrapper, UsageModel
from netra.tracer import Tracer
from netra.usage import Usage
from netra.utils import resolve_cost_excluded_instruments, resolve_root_instruments

logger = get_logger(__name__)


class Netra:
    """
    Main SDK class. Call Netra.init(...) at the start of your application
    to configure OpenTelemetry and enable all instrumentations.
    """

    _initialized = False
    # Use RLock so the thread that already owns the lock can re-acquire it safely
    _init_lock = threading.RLock()
    _subprocess_ctx_token = None
    _metrics_enabled = False

    @classmethod
    def is_initialized(cls) -> bool:
        """
        Thread-safe check if Netra has been initialized.

        Returns:
            bool: True if Netra has been initialized, False otherwise
        """
        with cls._init_lock:
            return cls._initialized

    @classmethod
    def init(
        cls,
        app_name: Optional[str] = None,
        headers: Optional[str | Dict[str, str]] = None,
        disable_batch: Optional[bool] = None,
        trace_content: Optional[bool] = None,
        debug_mode: Optional[bool] = None,
        resource_attributes: Optional[Dict[str, Any]] = None,
        environment: Optional[str] = None,
        enable_scrubbing: Optional[bool] = None,
        blocked_spans: Optional[List[str]] = None,
        instruments: Optional[AbstractSet[NetraInstruments]] = None,
        block_instruments: Optional[AbstractSet[NetraInstruments]] = None,
        enable_metrics: Optional[bool] = None,
        metrics_export_interval_ms: Optional[int] = None,
        export_auto_metrics: Optional[bool] = None,
        root_instruments: Optional[AbstractSet[NetraInstruments]] = None,
        cost_excluded_instruments: Optional[AbstractSet[NetraInstruments]] = None,
    ) -> None:
        """
        Thread-safe initialization of Netra.

        Args:
            app_name: Name of the application
            headers: Headers to be sent to the server
            disable_batch: Whether to disable batch processing
            trace_content: Whether to trace content
            debug_mode: Whether to enable debug mode
            resource_attributes: Resource attributes to be sent to the server
            environment: Environment to be sent to the server
            enable_scrubbing: Whether to enable scrubbing
            blocked_spans: List of spans to be blocked
            instruments: Set of instruments to be enabled for non-root spans.
                Defaults to ``DEFAULT_INSTRUMENTS`` when ``None``.  Pass a set
                containing ``NetraInstruments.ALL`` to enable every
                instrumentation available in the user's environment (legacy
                behaviour).
            block_instruments: Set of instruments to be blocked.  Defaults to
                ``None`` (no instruments blocked).  Applied to both
                ``instruments`` (non-root) and ``root_instruments``
                independently.  Pass a set containing ``NetraInstruments.ALL``
                to block every instrumentation.
            enable_metrics: Whether to enable OTLP custom metrics export (default: False)
            metrics_export_interval_ms: Metrics push interval in milliseconds (default: 60000)
            export_auto_metrics: Whether to export OTel auto-instrumented metrics (default: False)
            root_instruments: Set of instruments allowed to produce root-level
                spans.  Independent of ``instruments``.  Defaults to
                ``DEFAULT_INSTRUMENTS_FOR_ROOT`` when ``None``.  When a root
                span comes from an instrumentation outside this set, only that
                span is dropped — its children are reparented onto its parent
                (a true root's children become the new roots).  The peel then
                repeats: if a promoted child is itself from a non-root
                instrumentation it is dropped too, recursively, until a
                surviving span is reached.  This keeps LLM/vector spans that
                originate under an unwanted server root without emitting the server span itself.
                Pass a set containing ``NetraInstruments.ALL`` to allow all
                instrumentations to produce root spans (legacy behaviour).
            cost_excluded_instruments: Set of instruments whose LLM cost is
                reported somewhere else, such as a custom span in a proxy or
                gateway layer.  Spans from these instrumentations are exported
                without their usage attributes (``netra.usage``, every
                ``gen_ai.usage.*`` and ``llm.usage.*`` key, and
                ``gen_ai.audio.duration``), so Netra records no cost or token
                counts for them.  Model, prompts and completions are kept.
                Defaults to ``None`` (nothing excluded).  A set containing
                ``NetraInstruments.ALL`` excludes every instrumentation.  Spans
                created with ``Netra.start_span`` or the decorators are never
                affected, so usage set on them is still priced.

        Returns:
            None
        """
        with cls._init_lock:
            if cls._initialized:
                logger.notice("Netra.init() called more than once; ignoring subsequent calls.")
                return

            # Build Config
            cfg = Config(
                app_name=app_name,
                headers=headers,
                disable_batch=disable_batch,
                trace_content=trace_content,
                debug_mode=debug_mode,
                resource_attributes=resource_attributes,
                environment=environment,
                enable_scrubbing=enable_scrubbing,
                blocked_spans=blocked_spans,
                enable_metrics=enable_metrics,
                metrics_export_interval_ms=metrics_export_interval_ms,
                export_auto_metrics=export_auto_metrics,
            )

            # Register as the process-active config so global/static consumers
            # (span processors, SessionManager, exporter helpers) resolve their
            # limits off this init-time instance instead of import-time defaults.
            set_active_config(cfg)

            # Configure logging based on debug mode
            configure_package_logging(debug_mode=cfg.debug_mode)

            effective_instruments = instruments if instruments is not None else DEFAULT_INSTRUMENTS

            resolved_root = resolve_root_instruments(
                root_instruments=root_instruments,
                block_instruments=block_instruments,
            )

            # Initialize tracer (OTLP exporter, span processor, resource)
            Tracer(
                cfg,
                root_instrument_names=resolved_root,
                cost_excluded_instrument_names=resolve_cost_excluded_instruments(cost_excluded_instruments),
            )

            # Gate session baggage by destination host for every injector, before
            # any instrumentor can call the global propagator.
            try:
                from netra.instrumentation.http.propagation import install_gated_propagator

                install_gated_propagator()
            except Exception as e:
                logger.warning("Failed to install host-gated baggage propagator: %s", e, exc_info=True)

            # Restore parent trace context when running as a subprocess.
            try:
                from netra.instrumentation.libraries.subprocess.utils import extract_subprocess_context

                cls._subprocess_ctx_token = extract_subprocess_context()
            except Exception as e:
                logger.error("Failed to restore parent process trace context: %s", e)

            # Initialize metrics pipeline when explicitly enabled
            if cfg.enable_metrics:
                try:
                    MetricsSetup(cfg)
                    cls._metrics_enabled = True
                except Exception as e:
                    logger.warning("Failed to initialize metrics pipeline: %s", e, exc_info=True)

            # Initialize evaluation client and expose as class attribute
            try:
                cls.evaluation = Evaluation(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize evaluation client: %s", e, exc_info=True)
                cls.evaluation = None  # type:ignore[attr-defined]

            # Initialize usage client and expose as class attribute
            try:
                cls.usage = Usage(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize usage client: %s", e, exc_info=True)
                cls.usage = None  # type:ignore[attr-defined]

            # Initialize dashboard client and expose as class attribute
            try:
                cls.dashboard = Dashboard(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize dashboard client: %s", e, exc_info=True)
                cls.dashboard = None  # type:ignore[attr-defined]

            # Initialize prompts client and expose as class attribute
            try:
                cls.prompts = Prompts(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize prompts client: %s", e, exc_info=True)
                cls.prompts = None  # type:ignore[attr-defined]

            # Initialize simulation client and expose as class attribute
            try:
                cls.simulation = Simulation(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize simulation client: %s", e, exc_info=True)
                cls.simulation = None  # type:ignore[attr-defined]

            # Initialize models client and expose as class attribute
            try:
                cls.models = Models(cfg)  # type:ignore[attr-defined]
            except Exception as e:
                logger.warning("Failed to initialize models client: %s", e, exc_info=True)
                cls.models = None  # type:ignore[attr-defined]

            # Instrument all supported modules
            init_instrumentations(
                should_enrich_metrics=True,
                instruments=effective_instruments,
                block_instruments=block_instruments,
            )

            cls._initialized = True
            logger.info("Netra successfully initialized.")

            # Ensure cleanup at process exit
            atexit.register(cls.shutdown)

    @classmethod
    def shutdown(cls) -> None:
        """Flush all pending telemetry and release SDK resources.

        The subprocess parent-context token is detached to match the
        attachment done in :meth:`init`.  All logging is guarded against closed
        streams that may occur during ``atexit`` teardown.
        """
        with cls._init_lock:
            if cls._subprocess_ctx_token is not None:
                try:
                    context_api.detach(cls._subprocess_ctx_token)
                except Exception:
                    pass
                finally:
                    cls._subprocess_ctx_token = None
            # Close the root span of any LiveKit call whose session never closed.
            # MUST run before the tracer provider is flushed and shut down: a span
            # ended after that point never reaches the exporter, and losing this one
            # loses the whole call's root.
            try:
                from netra.instrumentation.libraries.livekit.call_span import end_all_call_spans

                end_all_call_spans()
            except ImportError:
                pass
            except Exception:
                logger.warning("Failed to close open LiveKit call spans", exc_info=True)
            # Flush and shutdown the tracer provider
            try:
                provider = trace.get_tracer_provider()
                if hasattr(provider, "force_flush"):
                    provider.force_flush()
                if hasattr(provider, "shutdown"):
                    provider.shutdown()
            except Exception:
                pass
            # Flush and shutdown the metrics provider
            if cls._metrics_enabled:
                try:
                    meter_provider = otel_metrics.get_meter_provider()
                    if hasattr(meter_provider, "force_flush"):
                        meter_provider.force_flush()
                    # _NetraOwnedMeterProvider.shutdown() is a no-op for third-party
                    # callers (see netra/meter.py); Netra's own teardown must use the
                    # owner entry point or metrics are never flushed at exit.
                    if hasattr(meter_provider, "shutdown_as_owner"):
                        meter_provider.shutdown_as_owner()
                    elif hasattr(meter_provider, "shutdown"):
                        meter_provider.shutdown()
                except Exception:
                    pass
            # Backstop for LiveKit calls whose session never closed cleanly, so
            # their captured audio is flushed rather than abandoned in a queue.
            try:
                from netra.instrumentation.libraries.livekit.audio_capture import close_all_audio_capture

                close_all_audio_capture()
            except ImportError:
                pass
            except Exception:
                logger.warning("Failed to shut down LiveKit audio capture", exc_info=True)
            # Close simulation HTTP client
            if hasattr(cls, "simulation") and cls.simulation is not None:
                try:
                    cls.simulation.close()
                except Exception:
                    pass
            if hasattr(cls, "prompts") and cls.prompts is not None:
                try:
                    cls.prompts.clear_cache()
                except Exception:
                    pass
            if hasattr(cls, "models") and cls.models is not None:
                try:
                    cls.models.clear_cache()
                except Exception:
                    pass

    @classmethod
    def get_meter(cls, name: str = "netra", version: Optional[str] = None) -> otel_metrics.Meter:
        """
        Return an OpenTelemetry ``Meter`` for recording custom metrics.

        This follows the same pattern as Datadog, New Relic, and other OTel-compatible
        platforms: a named ``Meter`` is obtained from the global metrics API, backed by
        whichever ``MeterProvider`` was installed during ``Netra.init()``.

        If ``enable_metrics=False`` was passed to ``init()``, a no-op ``Meter`` is
        returned — instrumented code never needs to guard against ``None``.

        Args:
            name:    Instrumentation scope name, e.g. ``"payment_service"`` or
                     ``"my_agent"``.  Defaults to ``"netra"``.
            version: Optional scope version string.

        Returns:
            An OTel ``Meter`` instance.

        Example::

            meter = Netra.get_meter("order_service")

            # Counter — total requests processed
            requests = meter.create_counter("order.requests", unit="1")
            requests.add(1, {"status": "success"})

            # Histogram — end-to-end latency
            latency = meter.create_histogram("order.latency_ms", unit="ms")
            latency.record(42, {"provider": "stripe"})

            # Gauge (via UpDownCounter) — queue depth
            queue_depth = meter.create_up_down_counter("order.queue_depth", unit="1")
            queue_depth.add(5)
        """
        if not cls._initialized:
            logger.notice("Netra.get_meter() called before Netra.init(); returning no-op meter.")
        return _get_meter(name, version)

    @classmethod
    def set_session_id(cls, session_id: str) -> None:
        """
        Set session_id context attributes for all spans.

        Sticky to the current thread/task; in worker loops wrap each job in
        :meth:`session_scope` or call :meth:`clear_session_context`.

        Args:
            session_id: Session identifier
        """
        if not isinstance(session_id, str):
            logger.notice(
                f"netra: set_session_id: session_id must be a string, got {type(session_id)}", level=NoticeLevel.ERROR
            )
            return
        if session_id:
            SessionManager.set_session_context("session_id", session_id)
        else:
            logger.notice("netra: set_session_id: Session ID must be provided for setting session_id.")

    @classmethod
    def set_user_id(cls, user_id: str) -> None:
        """
        Set user_id context attributes for all spans.

        Sticky to the current thread/task; in worker loops wrap each job in
        :meth:`session_scope` or call :meth:`clear_session_context`.

        Args:
            user_id: User identifier
        """
        if not isinstance(user_id, str):
            logger.notice(f"netra: set_user_id: user_id must be a string, got {type(user_id)}", level=NoticeLevel.ERROR)
            return
        if user_id:
            SessionManager.set_session_context("user_id", user_id)
        else:
            logger.notice("netra: set_user_id: User ID must be provided for setting user_id.")

    @classmethod
    def set_tenant_id(cls, tenant_id: str) -> None:
        """
        Set tenant_id context attributes for all spans.

        Sticky to the current thread/task; in worker loops wrap each job in
        :meth:`session_scope` or call :meth:`clear_session_context`.

        Args:
            tenant_id: Tenant identifier
        """
        if not isinstance(tenant_id, str):
            logger.notice(
                f"netra: set_tenant_id: tenant_id must be a string, got {type(tenant_id)}", level=NoticeLevel.ERROR
            )
            return
        if tenant_id:
            SessionManager.set_session_context("tenant_id", tenant_id)
        else:
            logger.notice("netra: set_tenant_id: Tenant ID must be provided for setting tenant_id.")

    @classmethod
    @contextmanager
    def session_scope(
        cls,
        *,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Generator[None, None, None]:
        """
        Scope session_id, user_id and tenant_id to a block of code.

        On exit the context is restored, discarding any ids set inside the block.
        For each field, ``None`` inherits the enclosing value and ``""`` removes it
        for the block. A value that is not a string is reported and also removes it.

        Use it in a ``with`` statement. As a decorator on an async or generator
        function it has no effect, and a ``yield`` inside the block can leak the ids
        to the code consuming the generator.

        Args:
            session_id: Session identifier for spans started in the block.
            user_id: User identifier for spans started in the block.
            tenant_id: Tenant identifier for spans started in the block.

        Yields:
            None.
        """
        fields: Dict[str, str] = {}
        for name, value in (("session_id", session_id), ("user_id", user_id), ("tenant_id", tenant_id)):
            if value is None:
                continue
            if not isinstance(value, str):
                logger.notice(
                    f"netra: session_scope: {name} must be a string, got {type(value)}", level=NoticeLevel.ERROR
                )
                # The caller meant to replace the enclosing id, so don't fall back to it.
                value = ""
            fields[name] = value
        with SessionManager.session_scope(**fields):
            yield

    @classmethod
    def clear_session_context(cls) -> None:
        """
        Remove session_id, user_id and tenant_id from the current context.

        The old ids come back when an enclosing span, decorated function or
        :meth:`session_scope` exits, so in a worker call this before the job's span
        opens. Spans already started keep their ids.
        """
        SessionManager.clear_session_context()

    @classmethod
    def update_span_name(cls, name: str) -> None:
        """
        Rename the currently active span, keeping its entity name in sync.

        For a span opened by ``@agent`` / ``@task`` / ``@workflow`` / ``@span`` or by
        ``start_span`` with an AGENT or TOOL type, this also updates its
        ``netra.<entity>.name`` and the name inherited by child spans started after
        this call. Child spans already started keep the old name. Only the active
        span is renamed: called inside a child span, the enclosing agent is untouched.
        With no active span it logs a warning and does nothing.

        Args:
            name: The new span name
        """
        if not isinstance(name, str) or not name:
            logger.notice("netra: update_span_name: name must be a non-empty string; ignoring")
            return
        span = trace.get_current_span()
        if not span.get_span_context().is_valid:
            logger.warning("update_span_name: no active span to rename")
            return
        SessionManager.update_span_name(span, name)

    @classmethod
    def set_custom_attributes(cls, key: str, value: Any) -> None:
        """
        Set a custom attribute on the current active span.

        Args:
            key: Custom attribute key
            value: Custom attribute value
        """
        if key and value:
            SessionManager.set_attribute_on_active_span(f"{Config.LIBRARY_NAME}.custom.{key}", value)
        else:
            logger.notice("netra: Both key and value must be provided for custom attributes.")
            return

    @classmethod
    def set_custom_event(cls, event_name: str, attributes: Any) -> None:
        """
        Set custom event in the current active span.

        Args:
            event_name: Name of the custom event
            attributes: Attributes of the custom event
        """
        if event_name and attributes:
            SessionManager.set_custom_event(event_name, attributes)
        else:
            logger.notice("netra: Both event_name and attributes must be provided for custom events.")

    @classmethod
    def record_exception(
        cls,
        exception: BaseException,
        attributes: Optional[Dict[str, Any]] = None,
        escaped: Optional[bool] = False,
    ) -> None:
        """Record a caught exception on the currently active span.

        Use this inside ``except`` blocks to attach exception details to the
        current span when the exception is being handled and will not propagate
        to the SDK's automatic capture logic.

        The method adds a standard OpenTelemetry exception event (with type,
        message, and stacktrace), sets the span status to ERROR, and records
        the ``netra.error_message`` attribute for consistency with the rest of
        the SDK.

        Args:
            exception: The exception instance to record.
            attributes: Optional extra attributes to attach to the exception
                event.

        Example::

            @workflow
            def process_order(order_id: str) -> str:
                try:
                    result = call_payment_api(order_id)
                except PaymentError as exc:
                    Netra.record_exception(exc)
                    return "fallback_result"
                return result
        """
        if not isinstance(exception, BaseException):
            logger.notice(
                "netra: record_exception: exception must be a BaseException instance, got %s",
                type(exception),
                level=NoticeLevel.ERROR,
            )
            return
        SessionManager.record_exception(exception, attributes=attributes, escaped=escaped)

    @classmethod
    def add_conversation(cls, conversation_type: ConversationType, role: str, content: Any) -> None:
        """
        Append a conversation entry to the current active span.

        Args:
            conversation_type: Type of the conversation
            role: Role of the conversation
            content: Content of the conversation
        """
        SessionManager.add_conversation(conversation_type=conversation_type, role=role, content=content)

    @classmethod
    def set_input(cls, value: Any) -> None:
        """
        Set the input attribute on the current active span.

        Args:
            value: The input value to record
        """
        SessionManager.set_input(value)

    @classmethod
    def set_output(cls, value: Any) -> None:
        """
        Set the output attribute on the current active span.

        Args:
            value: The output value to record
        """
        SessionManager.set_output(value)

    @classmethod
    def set_root_input(cls, value: Any) -> None:
        """
        Set the input attribute on the root span of the current trace.

        Args:
            value: The input value to record
        """
        SessionManager.set_root_input(value)

    @classmethod
    def set_root_output(cls, value: Any) -> None:
        """
        Set the output attribute on the root span of the current trace.

        Args:
            value: The output value to record
        """
        SessionManager.set_root_output(value)

    @classmethod
    def set_root_output_stream(cls, value: Any) -> Any:
        """
        Wrap a **single-pass stream** so the accumulated output is set on the root span
        when iteration ends.

        *value* must be a true iterator (an object with ``__next__`` or ``__anext__``),
        such as an LLM streaming response or a generator.  The caller **must** reassign
        the return value and iterate the wrapper — not the original::

            stream = Netra.set_root_output_stream(stream)    # reassign!
            for chunk in stream:                             # iterate the wrapper
                ...

        For static, fully-materialised values (``list``, ``dict``, ``str``, etc.) use
        :meth:`set_root_output` instead.  If a re-iterable collection is passed here by
        mistake, the output is set eagerly on the root span and a warning is logged.

        Supports both sync and async streams.  Returns *value* unchanged if no active trace
        context exists or if *value* is not iterable.

        Args:
            value: The stream to wrap (Netra-instrumented or any generic single-pass iterator).

        Returns:
            A wrapped stream proxy, or *value* unchanged if wrapping is not possible.
        """
        return SessionManager.set_root_output_stream(value)

    @classmethod
    def start_span(
        cls,
        name: str,
        attributes: Optional[Dict[str, str]] = None,
        module_name: str = "combat_sdk",
        as_type: Optional[SpanType] = SpanType.SPAN,
    ) -> SpanWrapper:
        """
        Start a new span.

        Args:
            name: Name of the span
            attributes: Attributes of the span
            module_name: Name of the module
            as_type: Type of the span (SPAN, TOOL, GENERATION, EMBEDDING, AGENT)

        Returns:
            SpanWrapper: SpanWrapper object
        """
        return SpanWrapper(name, attributes, module_name, as_type=as_type)

    @classmethod
    def get_trace_id(cls) -> Optional[str]:
        """
        Return the trace ID of the currently active span.

        Returns:
            str: 32-character lowercase hex trace ID, or None if no active span exists.
        """
        return SessionManager.get_trace_id()


__all__ = [
    "Netra",
    "UsageModel",
    "ActionModel",
    "SpanType",
    "Prompts",
    "ConversationType",
    "NetraInstruments",
    "DEFAULT_INSTRUMENTS",
    "DEFAULT_INSTRUMENTS_FOR_ROOT",
]
