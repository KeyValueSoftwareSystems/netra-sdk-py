import threading
from typing import Any, Dict, FrozenSet, Optional, Set

import requests  # type: ignore[import-untyped, unused-ignore]
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk import trace as sdk_trace
from opentelemetry.sdk.resources import DEPLOYMENT_ENVIRONMENT, SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from netra.config import Config
from netra.exporters import FilteringSpanExporter, TrialAwareOTLPExporter
from netra.netra_logger import get_logger

logger = get_logger(__name__)

_provider_install_lock = threading.Lock()

MISSING_ENDPOINT_NOTICE = (
    "netra: NETRA_OTLP_ENDPOINT is not set, so traces will NOT be sent to Netra (spans are printed to "
    "the console instead) and Netra API calls are disabled. Fix: set NETRA_OTLP_ENDPOINT to "
    "https://api.getnetra.ai/telemetry (or https://api.eu.getnetra.ai/telemetry for EU projects)."
)

EARLIER_PROCESSORS_NOTICE = (
    "netra: trace_content is off, but span processors were added to the existing TracerProvider before "
    "Netra.init(). Their exporters may still send content such as prompts, replies, SQL and URL query "
    "strings. Fix: call Netra.init() before adding other span processors."
)


def _has_foreign_span_processors(provider: sdk_trace.TracerProvider) -> bool:
    """Return True if *provider* already has span processors that Netra did not install."""
    if getattr(provider, "_netra_processors_installed", False):
        return False
    # The SDK has no public way to list processors. If the private field is gone, assume there are some.
    processors = getattr(getattr(provider, "_active_span_processor", None), "_span_processors", None)
    return processors is None or len(processors) > 0


class Tracer:
    """
    Configures Netra's OpenTelemetry tracer with OTLP exporter (or Console exporter as fallback)
    and appropriate span processors.
    """

    def __init__(
        self,
        cfg: Config,
        root_instrument_names: Optional[Set[str]] = None,
        cost_excluded_instrument_names: FrozenSet[str] = frozenset(),
    ) -> None:
        """Initialize the Netra tracer with the provided configuration.

        Args:
            cfg: Configuration object with tracer settings
            root_instrument_names: Optional set of instrumentation-name strings
                that are allowed to produce root-level spans.  When provided, a
                ``RootInstrumentFilterProcessor`` is installed that discards root
                spans (and their entire subtree) from all other instrumentations.
            cost_excluded_instrument_names: Instrumentation-name strings whose
                spans have their usage attributes removed before export, so core
                records no cost for them.  Empty by default.
        """
        self.cfg = cfg
        self._root_instrument_names = root_instrument_names
        self._cost_excluded_instrument_names = cost_excluded_instrument_names
        self._setup_tracer()

    def _setup_tracer(self) -> None:
        """Set up the OpenTelemetry tracer with appropriate exporters and processors.

        Creates a resource with service name and custom attributes,
        configures the appropriate exporter (OTLP or Console fallback),
        and sets up either a batch or simple span processor based on configuration.
        """
        # Create Resource with service.name + custom attributes
        resource_attrs: Dict[str, Any] = {
            SERVICE_NAME: self.cfg.app_name,
            DEPLOYMENT_ENVIRONMENT: self.cfg.environment,
        }
        if self.cfg.resource_attributes:
            resource_attrs.update(self.cfg.resource_attributes)
        resource = Resource(attributes=resource_attrs)

        # Build TracerProvider
        current_provider = trace.get_tracer_provider()
        if isinstance(current_provider, sdk_trace.TracerProvider):
            provider = current_provider
            logger.info("Reusing existing TracerProvider. Possible loss of Resource attributes")
            if not getattr(self.cfg, "trace_content", True) and _has_foreign_span_processors(provider):
                # Processors already on this provider run before Netra's, so an
                # exporter the application registered earlier can receive spans
                # before ContentGatingSpanProcessor strips their content.
                logger.notice(EARLIER_PROCESSORS_NOTICE)
        else:
            provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(provider)
            logger.info("Using Netra TracerProvider")

        with _provider_install_lock:
            if getattr(provider, "_netra_processors_installed", False):
                logger.info("Netra processors already installed on provider; skipping setup")
                return

            if not self.cfg.otlp_endpoint:
                logger.notice(MISSING_ENDPOINT_NOTICE)
                exporter = ConsoleSpanExporter()
            else:
                # Netra owns the session so TrialAwareOTLPExporter can intercept responses without
                # reaching into OTLPSpanExporter internals (its _session is gone from OTel 1.45).
                session = requests.Session()
                otlp_exporter = OTLPSpanExporter(
                    endpoint=self._format_endpoint(self.cfg.otlp_endpoint),
                    headers=self.cfg.headers,
                    session=session,
                )
                # Wrap with TrialAwareOTLPExporter to intercept response
                exporter = TrialAwareOTLPExporter(otlp_exporter, session=session)
            original_exporter = exporter
            try:
                patterns = getattr(self.cfg, "blocked_spans", None) or []
                exporter = FilteringSpanExporter(exporter, patterns)
                if patterns:
                    logger.info("Enabled FilteringSpanExporter with %d global pattern(s)", len(patterns))
                else:
                    logger.info("Enabled FilteringSpanExporter with local-only rules")
            except (ValueError, TypeError) as e:
                logger.warning("Failed to enable FilteringSpanExporter: %s; using unwrapped exporter", e)
                exporter = original_exporter

            from netra.processors import (
                ContentGatingSpanProcessor,
                InstrumentationSpanProcessor,
                LlmTraceIdentifierSpanProcessor,
                LocalFilteringSpanProcessor,
                RootInstrumentFilterProcessor,
                RootSpanProcessor,
                ScrubbingSpanProcessor,
                SessionSpanProcessor,
                SpanIOProcessor,
            )

            # ORDER MATTERS: RootInstrumentFilterProcessor must precede the exporting
            # span processor added below. It stamps the root-block candidacy marker in
            # on_end, on the same ReadableSpan object that the exporter later reads;
            # a processor registered after the exporting one would mark the span only
            # after it had already been queued for export.
            if self._root_instrument_names is not None:
                provider.add_span_processor(RootInstrumentFilterProcessor(self._root_instrument_names))

            provider.add_span_processor(LocalFilteringSpanProcessor())
            # ORDER MATTERS: InstrumentationSpanProcessor must precede SpanIOProcessor
            # because SpanIOProcessor chains its writes through InstrumentationSpanProcessor's
            # wrapped set_attribute for truncation. See _wrap_set_attribute docstrings.
            # It also redacts sensitive HTTP header attributes in on_end (see its
            # own docstring), which must precede the exporting span processor added
            # below -- satisfied here with room to spare.
            provider.add_span_processor(InstrumentationSpanProcessor(self._cost_excluded_instrument_names))
            provider.add_span_processor(SessionSpanProcessor())
            provider.add_span_processor(SpanIOProcessor())
            provider.add_span_processor(LlmTraceIdentifierSpanProcessor())

            # Adding RootSpanProcessor after LlmTraceIdentifierSpanProcessor
            # to ensure the on_end function in LlmTraceIdentifierSpanProcessor
            # can get root_span correctly using RootSpanProcessor
            provider.add_span_processor(RootSpanProcessor())

            if self.cfg.enable_scrubbing:
                provider.add_span_processor(ScrubbingSpanProcessor())  # type: ignore[no-untyped-call]

            # ORDER MATTERS: ContentGatingSpanProcessor must be the last processor before
            # the exporting one, so no processor's on_end can put content back on a
            # span after it has been stripped.
            if not getattr(self.cfg, "trace_content", True):
                provider.add_span_processor(ContentGatingSpanProcessor())

            if self.cfg.disable_batch:
                provider.add_span_processor(SimpleSpanProcessor(exporter))
            else:
                provider.add_span_processor(BatchSpanProcessor(exporter))

            setattr(provider, "_netra_processors_installed", True)

            logger.info(
                "Netra initialized: endpoint=%s, disable_batch=%s",
                self.cfg.otlp_endpoint,
                self.cfg.disable_batch,
            )

    def _format_endpoint(self, endpoint: str) -> str:
        """Format the OTLP endpoint URL to ensure it ends with '/v1/traces'.

        Args:
            endpoint: Base OTLP endpoint URL

        Returns:
            Properly formatted endpoint URL
        """
        if not endpoint.endswith("/v1/traces"):
            return endpoint.rstrip("/") + "/v1/traces"
        return endpoint
