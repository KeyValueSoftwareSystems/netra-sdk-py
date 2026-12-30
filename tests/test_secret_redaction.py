"""Secrets must not reach a span through the API key, header values or URLs.

* H-2: a ``NETRA_API_KEY`` or header value with stray whitespace made every
  export fail, and the upstream exporter logged the full key on each batch.
* H-5: ``x-goog-api-key``, ``x-amz-security-token`` and similar credential
  headers were exported verbatim because only seven names were redacted.
* H-6: only ``user:pass@`` was stripped from URLs, so ``?key=``, presigned
  signatures and OAuth codes were exported in ``http.url``.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import requests
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from netra import config as config_module
from netra.config import Config
from netra.instrumentation.http.headers import (
    REDACTED,
    is_sensitive_header,
    sanitize_asgi_headers,
    sanitize_header_mapping,
)
from netra.instrumentation.http.url import REDACTED_VALUE, redact_query_secrets, redact_url_secrets
from netra.instrumentation.libraries.agno.utils import build_scope_url
from netra.instrumentation.libraries.fastapi.utils import build_request_url
from netra.instrumentation.libraries.httpx.wrappers import send_wrapper
from netra.instrumentation.libraries.requests.wrappers import send_wrapper as requests_send_wrapper
from netra.processors import instrumentation_span_processor as processor_module
from netra.processors.content_gating_span_processor import ContentGatingSpanProcessor
from netra.processors.instrumentation_span_processor import InstrumentationSpanProcessor

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_active_config():
    """Isolate the process-global active config from other tests."""
    original = config_module._active_config
    config_module._active_config = None
    try:
        yield
    finally:
        config_module._active_config = original


@pytest.fixture
def netra_endpoint(monkeypatch):
    # A test that ran Netra.init() leaves this off, and caplog would see no notices.
    monkeypatch.setattr(logging.getLogger("netra"), "propagate", True)
    monkeypatch.setenv("NETRA_OTLP_ENDPOINT", "https://api.getnetra.ai/telemetry")
    monkeypatch.delenv("NETRA_HEADERS", raising=False)


@pytest.fixture
def exporter():
    """A tracer provider with the instrumentation processor ahead of an in-memory exporter."""
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(InstrumentationSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(memory))
    memory.tracer = provider.get_tracer("test")
    return memory


def _notices(caplog):
    return [record.getMessage() for record in caplog.records if record.name == "netra.notice"]


class TestApiKeyWhitespace:
    """H-2: the key and header values are stripped before they become headers."""

    def test_trailing_newline_is_stripped_from_the_api_key(self, monkeypatch, netra_endpoint):
        monkeypatch.setenv("NETRA_API_KEY", "FAKEKEY123\n")

        config = Config()

        assert config.api_key == "FAKEKEY123"
        assert config.headers == {"x-api-key": "FAKEKEY123"}

    def test_whitespace_only_api_key_counts_as_missing(self, monkeypatch, netra_endpoint):
        monkeypatch.setenv("NETRA_API_KEY", "  \n")

        assert Config().api_key is None

    def test_api_key_with_an_embedded_control_character_is_dropped(self, monkeypatch, netra_endpoint, caplog):
        monkeypatch.setenv("NETRA_API_KEY", "FAKE\r\nKEY")

        config = Config()

        assert config.api_key is None
        messages = _notices(caplog)
        assert any("NETRA_API_KEY contains control characters" in message for message in messages)
        assert "FAKE" not in caplog.text

    def test_values_in_a_headers_dict_are_stripped(self, monkeypatch, netra_endpoint):
        monkeypatch.delenv("NETRA_API_KEY", raising=False)

        config = Config(headers={"x-tenant": " acme\n"})

        assert config.headers == {"x-tenant": "acme"}

    def test_a_header_with_a_control_character_is_skipped_and_named_without_its_value(
        self, monkeypatch, netra_endpoint, caplog
    ):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config = Config(headers={"x-tenant": "acme", "x-secret": "abc\r\ndef"})

        assert config.headers == {"x-tenant": "acme", "x-api-key": "KEY"}
        assert len(_notices(caplog)) == 1
        assert "x-secret" in _notices(caplog)[0]
        assert "abc" not in caplog.text
        assert "def" not in caplog.text

    @pytest.mark.parametrize("entry", ["x-secret=abc\ndef", "x-secret=abc%0Adef"], ids=["raw", "encoded"])
    def test_a_control_character_in_the_headers_string_is_reported_without_the_value(
        self, monkeypatch, netra_endpoint, caplog, entry
    ):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")
        monkeypatch.setenv("NETRA_HEADERS", f"x-tenant=acme,{entry}")

        config = Config()

        assert config.headers == {"x-tenant": "acme", "x-api-key": "KEY"}
        assert len(_notices(caplog)) == 1
        assert "x-secret" in _notices(caplog)[0]
        assert "abc" not in caplog.text

    @pytest.mark.parametrize(
        "entry",
        [
            "x-custom: S3CRET",
            "x-custom:S3CRET",
            "x-custom=S3CRET;b",
            'x-custom="S3CRET"',
            '{"x-custom": "S3CRET=="}',
            "authorization=Bearer S3CRET",
            "x-custom: S3CRET\n=",
        ],
    )
    def test_an_entry_opentelemetry_cannot_parse_is_dropped_without_logging_its_value(
        self, monkeypatch, netra_endpoint, caplog, entry
    ):
        monkeypatch.setattr(logging.getLogger("opentelemetry"), "propagate", True)
        monkeypatch.setenv("NETRA_API_KEY", "KEY")
        monkeypatch.setenv("NETRA_HEADERS", f"x-tenant=acme,{entry}")

        config = Config()

        assert config.headers == {"x-tenant": "acme", "x-api-key": "KEY"}
        assert len(_notices(caplog)) == 1
        assert "NETRA_HEADERS" in _notices(caplog)[0]
        assert "S3CRET" not in caplog.text

    def test_entries_opentelemetry_accepts_are_unchanged(self, monkeypatch, netra_endpoint, caplog):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")
        monkeypatch.setenv("NETRA_HEADERS", " authorization = Bearer%20T , x-b64=YWJj==,, x-empty=,X-Tab=a%09b")

        assert Config().headers == {
            "authorization": "Bearer T",
            "x-b64": "YWJj==",
            "x-empty": "",
            "x-tab": "a\tb",
            "x-api-key": "KEY",
        }
        assert _notices(caplog) == []

    def test_a_tab_is_rejected_in_a_header_name_only(self, monkeypatch, netra_endpoint, caplog):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        assert Config(headers={"x\ty": "S3CRET", "x-tenant": "a\tb"}).headers == {
            "x-tenant": "a\tb",
            "x-api-key": "KEY",
        }
        assert len(_notices(caplog)) == 1
        assert "S3CRET" not in caplog.text

    @pytest.mark.parametrize("name", [b"x-custom", 7, None], ids=["bytes", "int", "none"])
    def test_a_header_name_that_is_not_text_is_skipped(self, monkeypatch, netra_endpoint, caplog, name):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        assert Config(headers={name: "S3CRET", "x-tenant": "acme"}).headers == {"x-tenant": "acme", "x-api-key": "KEY"}
        assert len(_notices(caplog)) == 1
        assert "S3CRET" not in caplog.text

    @pytest.mark.parametrize("control", ["\r\n", "\x7f"], ids=["line-break", "del"])
    def test_a_rejected_api_key_is_not_also_reported_as_missing(self, monkeypatch, netra_endpoint, caplog, control):
        monkeypatch.setenv("NETRA_API_KEY", f"FAKE{control}KEY")

        assert Config().api_key is None
        assert "NETRA_API_KEY contains control characters" in _notices(caplog)[0]
        assert not [notice for notice in _notices(caplog) if "is not set" in notice]

    def test_a_missing_api_key_is_still_reported(self, monkeypatch, netra_endpoint, caplog):
        monkeypatch.setenv("NETRA_API_KEY", " \n")

        assert Config().api_key is None
        assert "NETRA_API_KEY is not set" in _notices(caplog)[0]

    def test_header_names_are_stripped(self, monkeypatch, netra_endpoint):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        assert Config(headers={" x-tenant\n": "acme"}).headers == {"x-tenant": "acme", "x-api-key": "KEY"}

    def test_a_header_name_with_a_control_character_is_dropped(self, monkeypatch, netra_endpoint, caplog):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        assert Config(headers={"x\ny": "acme"}).headers == {"x-api-key": "KEY"}
        assert len(_notices(caplog)) == 1
        assert "acme" not in caplog.text

    def test_a_key_with_a_trailing_newline_reaches_the_receiver_and_no_log(self):
        received = []

        class Receiver(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(self.headers["x-api-key"])
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        # Netra.init() changes the process for good (global tracer provider), so it gets its own.
        script = (
            "from netra import Netra\n"
            "Netra.init(app_name='test', disable_batch=True, debug_mode=True)\n"
            "with Netra.start_span('work'):\n"
            "    pass\n"
            "Netra.shutdown()\n"
        )
        server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            env = {name: value for name, value in os.environ.items() if not name.startswith(("NETRA_", "OTEL_"))}
            # "getnetra" in the path makes it a Netra endpoint, so the key is sent as x-api-key.
            env["NETRA_OTLP_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/getnetra"
            env["NETRA_API_KEY"] = "FAKEKEY123\n"
            env["PYTHONPATH"] = os.pathsep.join(sys.path)
            result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
            server.server_close()

        assert result.returncode == 0, result.stderr
        assert set(received) == {"FAKEKEY123"}
        assert "FAKEKEY123" not in result.stdout + result.stderr

    def test_the_callers_headers_dict_is_not_mutated(self, monkeypatch, netra_endpoint):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")
        headers = {"x-tenant": "acme"}

        Config(headers=headers)

        assert headers == {"x-tenant": "acme"}

    def test_clean_values_produce_no_warning(self, monkeypatch, netra_endpoint):
        monkeypatch.setenv("NETRA_API_KEY", "KEY")

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            config = Config(headers={"x-tenant": "acme\tcorp"})

        assert config.headers["x-tenant"] == "acme\tcorp"


class TestCredentialHeaders:
    """H-5: explicit credential headers and whole-segment matches are redacted."""

    @pytest.mark.parametrize(
        "header",
        [
            "x-goog-api-key",
            "x-amz-security-token",
            "ocp-apim-subscription-key",
            "x-csrf-token",
            "x-xsrf-token",
            "x-session-token",
            "x-client-secret",
            "x-webhook-signature",
            "x-db-password",
            "x-service-credential",
            "X-Custom-Api-Key",
            "apikey",
            "apiKey",
            "x-apikey",
            "api_key",
            "x_api_key",
            "x-authtoken",
            "x_client_secret",
        ],
    )
    def test_credential_headers_are_redacted_on_both_shapes(self, header):
        assert sanitize_header_mapping({header: "secret"})[header] == REDACTED
        assert sanitize_asgi_headers([(header.encode(), b"secret")])[header.lower()] == REDACTED

    @pytest.mark.parametrize(
        "header",
        [
            "x-ratelimit-remaining-tokens",
            "x-ratelimit-limit-tokens",
            "anthropic-ratelimit-tokens-remaining",
            "anthropic-ratelimit-input-tokens-limit",
            "idempotency-key",
            "sec-websocket-key",
            "keep-alive",
            "access-control-allow-credentials",
            "x-request-id",
            "content-type",
        ],
    )
    def test_debugging_headers_pass_through(self, header):
        assert sanitize_header_mapping({header: "value"})[header] == "value"
        assert not is_sensitive_header(header)

    def test_underscore_spelling_of_a_safe_header_still_passes_through(self):
        assert not is_sensitive_header("idempotency_key")

    def test_configured_extra_header_matches_either_separator(self, monkeypatch):
        monkeypatch.setenv("NETRA_REDACT_HEADERS", "x_custom_auth")
        config_module.set_active_config(Config())

        assert is_sensitive_header("x-custom-auth")
        assert is_sensitive_header("x_custom_auth")

    def test_configured_extra_headers_are_still_redacted(self, monkeypatch):
        monkeypatch.setenv("NETRA_REDACT_HEADERS", "x-tenant-id")
        config_module.set_active_config(Config())

        assert sanitize_header_mapping({"x-tenant-id": "acme"}) == {"x-tenant-id": REDACTED}

    def test_upstream_header_attributes_are_redacted_by_segment(self, exporter):
        with exporter.tracer.start_as_current_span("GET") as span:
            span.set_attribute("http.request.header.x_goog_api_key", ("AIzaFAKE",))
            span.set_attribute("http.response.header.x_ratelimit_remaining_tokens", ("9000",))

        attributes = exporter.get_finished_spans()[0].attributes
        assert attributes["http.request.header.x_goog_api_key"] == (REDACTED,)
        assert attributes["http.response.header.x_ratelimit_remaining_tokens"] == ("9000",)


# The names spec 3.2 lists, spelled as they appear in practice.
SECRET_NAMES = [
    "api_key",
    "api_keys",
    "X-Goog-Api-Key",
    "access_token",
    "x-session-token",
    "client_secret",
    "secrets",
    "db_password",
    "passwd",
    "pwd",
    "jwt",
    "credential",
    "credentials",
    "x-webhook-signature",
    "x-auth",
    "key",
    "code",
    "sig",
    "X-Serverless-Authorization",
    "X-Forwarded-Authorization",
    "X-Cookie",
    "x-key-passphrase",
    "pass",
    "auth_code",
    "authorization_code",
    "code_verifier",
    "assertion",
    "SAMLResponse",
    "bearer",
    "otp",
    "accessToken",
    "clientSecret",
]
KEPT_NAMES = [
    "cache-key",
    "x-cache-key",
    "surrogate-key",
    "x-surrogate-key",
    "partition-key",
    "x-partition-key",
    "x-token-count",
    "x-token-type",
    "page_token",
    "next_page_token",
    "sort_key",
    "monkey",
    "turkey",
    "hotkey",
    "idempotency-key",
    "pagetoken",
    "nextpagetoken",
    "cookie-consent-type",
    "x-cookie-policy",
    "authorization-id",
    "passenger",
    "bypass",
    "barcode",
]


def _send_with_httpx(tracer, url, headers):
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, headers=headers)))
    request = client.build_request("GET", url, headers=headers)
    send_wrapper(tracer)(client.send, client, (request,), {})


def _send_with_requests(tracer, url, headers):
    session = requests.Session()
    request = session.prepare_request(requests.Request("GET", url, headers=headers))
    response = requests.Response()
    response.status_code = 200
    response.headers.update(headers)
    response._content = b"{}"
    requests_send_wrapper(tracer)(lambda *args, **kwargs: response, session, (request,), {})


def _send_with_fastapi(tracer, url, headers):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from netra.instrumentation.libraries.fastapi.middleware import NetraFastAPIMiddleware

    app = fastapi.FastAPI()

    @app.get("/p")
    def endpoint():
        return fastapi.Response("{}", headers=headers)

    app.add_middleware(NetraFastAPIMiddleware, tracer=tracer)
    TestClient(app).get(url.removeprefix("https://h"), headers=headers)


@pytest.mark.parametrize("send", [_send_with_httpx, _send_with_requests, _send_with_fastapi])
class TestSecretNamesOnEveryTransport:
    """One rule for header and query parameter names, on each HTTP instrumentation."""

    @staticmethod
    def _recorded(exporter):
        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        attributes = dict(spans[0].attributes)
        request, response = json.loads(attributes["input"]), json.loads(attributes["output"])
        return attributes, request, response

    @pytest.mark.parametrize("name", SECRET_NAMES)
    def test_secret_names_are_redacted(self, exporter, send, name):
        send(exporter.tracer, f"https://h/p?{name}=s3cret&page=2", {name: "s3cret"})

        attributes, request, response = self._recorded(exporter)
        assert request["url"].endswith(f"/p?{name}={REDACTED_VALUE}&page=2")
        for recorded in (request, response):
            assert {k.lower(): v for k, v in recorded["headers"].items()}[name.lower()] == REDACTED
        assert "s3cret" not in str(attributes)

    @pytest.mark.parametrize("name", KEPT_NAMES)
    def test_exceptions_keep_their_value(self, exporter, send, name):
        send(exporter.tracer, f"https://h/p?{name}=value", {name: "value"})

        _, request, _ = self._recorded(exporter)
        assert request["url"].endswith(f"/p?{name}=value")
        assert {k.lower(): v for k, v in request["headers"].items()}[name] == "value"

    def test_a_configured_name_wins_over_the_exceptions(self, exporter, send, monkeypatch):
        monkeypatch.setenv("NETRA_REDACT_HEADERS", "Cache-Key")
        config_module.set_active_config(Config())

        send(exporter.tracer, "https://h/p?cache_key=value", {"cache-key": "value"})

        _, request, _ = self._recorded(exporter)
        assert request["url"].endswith(f"/p?cache_key={REDACTED_VALUE}")
        assert {k.lower(): v for k, v in request["headers"].items()}["cache-key"] == REDACTED


CALLBACK_URL = "https://u:p4ss@app/cb?code=s3cret&state=1#/r?token=s3cret"
REDACTED_CALLBACK_URL = "https://REDACTED:REDACTED@app/cb?code=REDACTED&state=1#/r?token=REDACTED"


class TestHeadersHoldingAUrl:
    """A URL in a header is redacted like the URL of the request itself."""

    @pytest.mark.parametrize(
        "name", ["Location", "Content-Location", "Referer", "X-Original-URL", "X-Forwarded-Uri", "HX-Redirect-Location"]
    )
    def test_secrets_in_the_url_are_redacted(self, name):
        assert sanitize_header_mapping({name: CALLBACK_URL}) == {name: REDACTED_CALLBACK_URL}
        assert sanitize_header_mapping({name: CALLBACK_URL.encode()}) == {name: REDACTED_CALLBACK_URL.encode()}
        assert sanitize_asgi_headers([(name.encode(), CALLBACK_URL.encode())]) == {name.lower(): REDACTED_CALLBACK_URL}

    @pytest.mark.parametrize("value", ["https://app/cb?state=1&next=%2Fhome#top", "/login", ""])
    def test_a_url_without_secrets_is_unchanged(self, value):
        assert sanitize_header_mapping({"Location": value}) == {"Location": value}

    def test_other_headers_that_contain_a_question_mark_are_unchanged(self):
        assert sanitize_header_mapping({"x-search": "what?code=x"}) == {"x-search": "what?code=x"}

    @pytest.mark.parametrize("shape", [str, lambda value: (value,)], ids=["text", "sequence"])
    def test_upstream_header_attributes_are_redacted(self, exporter, shape):
        key = "http.response.header.location"
        exporter.tracer.start_span("GET", attributes={key: shape(CALLBACK_URL)}).end()

        assert exporter.get_finished_spans()[0].attributes[key] == shape(REDACTED_CALLBACK_URL)


def test_aiohttp_redacts_the_recorded_url_and_sends_the_real_one():
    aiohttp = pytest.importorskip("aiohttp")
    from aiohttp import web

    from netra.instrumentation.libraries.aiohttp import AioHttpClientInstrumentor

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))  # without the processor that also redacts on end
    received = []

    async def handle(request):
        received.append(request.path_qs)
        return web.Response()

    async def call():
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            async with aiohttp.ClientSession() as session:
                await (await session.get(f"http://user:p4ss@127.0.0.1:{port}/p?api_key=s3cret&page=1")).read()
        finally:
            await runner.cleanup()
        return port

    app = web.Application()
    app.router.add_get("/p", handle)
    instrumentor = AioHttpClientInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        port = asyncio.run(call())
    finally:
        instrumentor.uninstrument()

    assert received == ["/p?api_key=s3cret&page=1"]
    attributes = memory.get_finished_spans()[0].attributes
    assert attributes["http.url"] == f"http://REDACTED:REDACTED@127.0.0.1:{port}/p?api_key=REDACTED&page=1"


URL_ATTRIBUTES = {
    "http.url": ("https://u:p4ss@h/p?api_key=s3cret&page=1", "https://REDACTED:REDACTED@h/p?api_key=REDACTED&page=1"),
    "url.full": ("https://h/p?sig=s3cret", "https://h/p?sig=REDACTED"),
    "http.target": ("/cb?code=s3cret", "/cb?code=REDACTED"),
    "url.query": ("access_token=s3cret&x=1", "access_token=REDACTED&x=1"),
    "gen_ai.request.url": ("https://h/a.wav?token=s3cret", "https://h/a.wav?token=REDACTED"),
    "gen_ai.request.callback": ("https://u:p4ss@h/cb", "https://REDACTED:REDACTED@h/cb"),
    "gen_ai.request.file_type": (
        "https://b.s3.amazonaws.com/o?X-Amz-Signature=s3cret",
        "https://b.s3.amazonaws.com/o?X-Amz-Signature=REDACTED",
    ),
}


class TestUpstreamSpans:
    """Spans written by other instrumentations are redacted when they end."""

    @staticmethod
    def _export(attributes, *, scope="test", limits=None, excluded=frozenset()):
        memory = InMemorySpanExporter()
        provider = TracerProvider(span_limits=limits)
        provider.add_span_processor(InstrumentationSpanProcessor(cost_excluded_instrument_names=excluded))
        provider.add_span_processor(SimpleSpanProcessor(memory))
        provider.get_tracer(scope).start_span("GET", attributes=attributes).end()
        return memory.get_finished_spans()[0]

    def test_every_url_attribute_and_credential_header_is_redacted_within_the_span_limits(self):
        urls = {key: before for key, (before, _) in URL_ATTRIBUTES.items()}
        header = "http.request.header.x_goog_api_key"
        attributes = {"dropped.1": 1, "dropped.2": 2, **urls, header: ("s3cret",)}

        span = self._export(attributes, limits=SpanLimits(max_span_attributes=8))

        assert dict(span.attributes) == {
            **{key: after for key, (_, after) in URL_ATTRIBUTES.items()},
            header: (REDACTED,),
        }
        assert span._attributes.maxlen == 8
        assert span.dropped_attributes == 2

    def test_urls_are_redacted_when_usage_is_removed_and_an_attribute_has_an_unexpected_type(self):
        span = self._export(
            {
                "http.url": 7,
                "url.full": ("https://h/p?api_key=s3cret", "https://h/p"),
                "gen_ai.request.url": "https://h/p?api_key=s3cret",
                "gen_ai.usage.prompt_tokens": 5,
            },
            scope="opentelemetry.instrumentation.openai.v1",
            excluded=frozenset({"openai"}),
        )

        assert dict(span.attributes) == {
            "http.url": 7,
            "url.full": ("https://h/p?api_key=REDACTED", "https://h/p"),
            "gen_ai.request.url": "https://h/p?api_key=REDACTED",
            "netra.instrumentation.name": "openai",
        }

    def test_a_url_given_as_bytes_is_redacted(self):
        # OpenTelemetry stores valid UTF-8 bytes as text, so only other bytes stay bytes.
        value = b"https://h/p?api_key=s3cret&q=\xff"

        redacted = processor_module._redact_attribute("http.url", value, frozenset())

        assert redacted == b"https://h/p?api_key=REDACTED&q=\xff"

    def test_an_attribute_that_fails_to_redact_does_not_stop_the_others(self, monkeypatch):
        def fail_on_target(url):
            if url.startswith("/"):
                raise RuntimeError("unexpected")
            return redact_url_secrets(url)

        monkeypatch.setattr(processor_module, "redact_url_secrets", fail_on_target)

        span = self._export({"http.target": "/cb?code=s3cret", "http.url": "https://h/p?code=s3cret"})

        assert dict(span.attributes) == {"http.target": REDACTED, "http.url": "https://h/p?code=REDACTED"}

    @pytest.mark.parametrize("trace_content", [True, False])
    def test_httpx_exports_no_secret_with_content_on_or_off(self, monkeypatch, trace_content):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", str(trace_content).lower())
        memory = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(InstrumentationSpanProcessor())
        if not trace_content:
            provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(memory))

        _send_with_httpx(
            provider.get_tracer("test"), "https://user:p4ss@h/p?q=shoes&api_key=s3cret#access_token=s3cret", {}
        )

        attributes = dict(memory.get_finished_spans()[0].attributes)
        kept_query = "?q=shoes&api_key=REDACTED#access_token=REDACTED" if trace_content else ""
        assert attributes["http.url"] == f"https://REDACTED:REDACTED@h/p{kept_query}"
        assert "s3cret" not in str(attributes)
        assert "p4ss" not in str(attributes)
        assert ("shoes" in str(attributes)) is trace_content

    def test_a_secret_after_the_fragment_is_removed_with_content_off(self, monkeypatch):
        monkeypatch.setenv("TRACELOOP_TRACE_CONTENT", "false")
        memory = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(InstrumentationSpanProcessor())
        provider.add_span_processor(ContentGatingSpanProcessor())
        provider.add_span_processor(SimpleSpanProcessor(memory))

        provider.get_tracer("test").start_span("GET", attributes={"http.url": "https://h/p#access_token=s3cret"}).end()

        assert memory.get_finished_spans()[0].attributes["http.url"] == "https://h/p#access_token=REDACTED"

    def test_an_internal_url_with_credentials_is_still_blocked(self):
        span = self._export({"http.url": "https://user:p4ss@api.getnetra.ai/v1?api_key=s3cret"})

        assert span.attributes["netra.local_blocked"] is True


class TestUrlRedaction:
    """H-6: secret query parameters are redacted; everything else is byte-identical."""

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (
                "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=AIzaFAKE",
                "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=REDACTED",
            ),
            (
                "https://b.s3.amazonaws.com/o.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256"
                "&X-Amz-Credential=AKIAFAKE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request"
                "&X-Amz-Date=20260101T000000Z&X-Amz-Expires=900&X-Amz-SignedHeaders=host"
                "&X-Amz-Security-Token=FwoFAKE&X-Amz-Signature=abc123",
                "https://b.s3.amazonaws.com/o.txt?X-Amz-Algorithm=AWS4-HMAC-SHA256"
                "&X-Amz-Credential=REDACTED"
                "&X-Amz-Date=20260101T000000Z&X-Amz-Expires=900&X-Amz-SignedHeaders=host"
                "&X-Amz-Security-Token=REDACTED&X-Amz-Signature=REDACTED",
            ),
            (
                "https://acct.blob.core.windows.net/c/b?sv=2022-11-02&se=2026-01-01&sp=r&sig=FAKE%2Bsig%3D",
                "https://acct.blob.core.windows.net/c/b?sv=2022-11-02&se=2026-01-01&sp=r&sig=REDACTED",
            ),
            (
                "https://app.example.com/oauth/callback?code=AUTHCODE&state=xyz",
                "https://app.example.com/oauth/callback?code=REDACTED&state=xyz",
            ),
            (
                "https://api.example.com/me?access_token=TOKEN&fields=id",
                "https://api.example.com/me?access_token=REDACTED&fields=id",
            ),
            (
                "https://app.example.com/cb#access_token=TOKEN&token_type=bearer",
                "https://app.example.com/cb#access_token=REDACTED&token_type=bearer",
            ),
            (
                "https://storage.googleapis.com/b/o?X-Goog-Credential=FAKE&X-Goog-Signature=FAKE&x=1",
                "https://storage.googleapis.com/b/o?X-Goog-Credential=REDACTED&X-Goog-Signature=REDACTED&x=1",
            ),
        ],
    )
    def test_secret_parameters_are_redacted(self, url, expected):
        assert redact_url_secrets(url) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "access_key",
            "api-key",
            "subscription-key",
            "auth_token",
            "auth",
            "secret",
            "private_token",
            "session_token",
            "client_assertion",
        ],
    )
    def test_credential_parameters_are_redacted_by_segment(self, name):
        assert redact_url_secrets(f"https://h/p?{name}=s3cret&page=2") == f"https://h/p?{name}={REDACTED_VALUE}&page=2"

    @pytest.mark.parametrize("name", ["token_type", "token_type_hint", "page", "keyword", "sort"])
    def test_parameters_naming_no_credential_pass_through(self, name):
        assert redact_url_secrets(f"https://h/p?{name}=value") == f"https://h/p?{name}=value"

    @pytest.mark.parametrize(
        "name", ["KEY", "Api_Key", "ACCESS_TOKEN", "Sig", "x-amz-signature", "api%5Fkey", "s%69g", "%63ode"]
    )
    def test_parameter_names_match_case_insensitively_and_decoded(self, name):
        assert redact_url_secrets(f"https://h/p?{name}=s3cret") == f"https://h/p?{name}={REDACTED_VALUE}"

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://h/#/cb?code=x", "https://h/#/cb?code=REDACTED"),
            ("https://h/#/cb?a=1&sig=x&b=2", "https://h/#/cb?a=1&sig=REDACTED&b=2"),
            ("https://h/#!/x?jwt=x", "https://h/#!/x?jwt=REDACTED"),
            ("https://h/#/cb#access_token=x&page=1", "https://h/#/cb#access_token=REDACTED&page=1"),
            ("https://h/p?x=1?code=x&y=2", "https://h/p?x=1?code=REDACTED&y=2"),
            ("https://h/p??code=x", "https://h/p??code=REDACTED"),
            ("https://h/p?code=a?b=c&y=2", "https://h/p?code=REDACTED&y=2"),
        ],
    )
    def test_secrets_after_a_second_question_mark_or_in_a_hash_route_are_redacted(self, url, expected):
        assert redact_url_secrets(url) == expected

    @pytest.mark.parametrize(
        "url",
        [
            "https://h/#/items?page=2&sort=name",
            "https://h/p?x=1?y=2&?z",
            "https://h/#/a=b?c=d#e",
            "https://api.example.com/v1/items?page=2&q=a%20b+c&empty=&flag&x=1",
            "https://api.example.com/v1/items?sort=name;desc",
            "https://api.example.com/v1/items",
            "https://api.example.com/v1/items?",
            "/relative/path?page=1",
            "https://api.example.com/v1/items?key=&page=1",
            "https://api.example.com/%7Euser/items#",
            "https://h/p?next=https://a:b@c",
            "",
        ],
    )
    def test_urls_with_nothing_to_redact_are_byte_identical(self, url):
        assert redact_url_secrets(url) == url

    def test_userinfo_credentials_are_still_stripped(self):
        assert redact_url_secrets("https://user:pass@h/p?key=k") == "https://REDACTED:REDACTED@h/p?key=REDACTED"

    def test_blank_values_and_order_are_preserved_around_redactions(self):
        assert redact_query_secrets("a=&key=k&b&c=3") == "a=&key=REDACTED&b&c=3"

    def test_fastapi_inbound_oauth_code_is_redacted(self):
        scope = {
            "scheme": "https",
            "server": ("app.example.com", 443),
            "path": "/oauth/callback",
            "query_string": b"code=AUTHCODE&state=xyz",
        }

        assert build_request_url(scope) == "https://app.example.com/oauth/callback?code=REDACTED&state=xyz"

    def test_agno_inbound_query_is_redacted(self):
        scope = {"scheme": "http", "server": ("h", 80), "path": "/run", "query_string": b"token=T&x=1"}

        assert build_scope_url(scope) == "http://h/run?token=REDACTED&x=1"

    def test_upstream_url_attributes_are_redacted_on_end(self, exporter):
        with exporter.tracer.start_as_current_span(
            "GET", attributes={"url.full": "https://h/p?key=AIzaFAKE&page=1"}
        ) as span:
            span.set_attribute("http.url", "https://h/p?sig=FAKE")
            span.set_attribute("http.target", "/cb?code=AUTHCODE")
            span.set_attribute("url.query", "access_token=T&x=1")

        attributes = exporter.get_finished_spans()[0].attributes
        assert attributes["url.full"] == "https://h/p?key=REDACTED&page=1"
        assert attributes["http.url"] == "https://h/p?sig=REDACTED"
        assert attributes["http.target"] == "/cb?code=REDACTED"
        assert attributes["url.query"] == "access_token=REDACTED&x=1"

    def test_httpx_span_records_the_redacted_url_and_sends_the_real_one(self, exporter):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200, json={"ok": True})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        request = client.build_request("GET", "https://generativelanguage.googleapis.com/v1/m?key=AIzaFAKE")

        send_wrapper(exporter.tracer)(client.send, client, (request,), {})

        assert seen == ["https://generativelanguage.googleapis.com/v1/m?key=AIzaFAKE"]
        span = exporter.get_finished_spans()[0]
        assert span.attributes["http.url"] == "https://generativelanguage.googleapis.com/v1/m?key=REDACTED"
        assert "AIzaFAKE" not in str(dict(span.attributes))
