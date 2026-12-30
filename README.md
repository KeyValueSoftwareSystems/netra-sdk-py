# Netra SDK

🚀 **Netra SDK** is a comprehensive Python library for AI application observability that provides OpenTelemetry-based monitoring, and tracing for LLM applications. It enables easy instrumentation, session tracking, and privacy-focused data analysis for AI systems.

## ✨ Key Features

- 🔍 **Comprehensive AI Observability**: Monitor LLM calls, vector database operations, and HTTP requests
- 📊 **OpenTelemetry Integration**: Industry-standard tracing and metrics
- 🎯 **Decorator Support**: Easy instrumentation with `@workflow`, `@agent`, `@task` and `@span` decorators
- 🔧 **Multi-Provider Support**: Works with OpenAI, Cohere, Google GenAI, Mistral, and more
- 📈 **Session Management**: Track user sessions and custom attributes
- 🌐 **HTTP Client Instrumentation**: Automatic tracing for aiohttp and httpx
- 💾 **Vector Database Support**: Weaviate, Qdrant, and other vector DB instrumentation
- 📋 **Prompt Management**: Fetch managed prompts from Netra with optional in-memory TTL caching
- 💰 **Model Pricing**: Fetch model pricing from Netra with optional in-memory TTL caching

## 📦 Installation

You can install the Netra SDK using pip:

```bash
pip install netra-sdk
```

Or, using Poetry:

```bash
poetry add netra-sdk
```


## 🚀 Quick Start

### Set the Endpoint and API Key

Set these before you call `Netra.init()`, wherever your app runs (your shell, Docker containers, CI jobs). Without `NETRA_OTLP_ENDPOINT`, the SDK prints spans to the console instead of sending them to Netra, and your dashboard stays empty.

```bash
# US region
export NETRA_OTLP_ENDPOINT="https://api.getnetra.ai/telemetry"
# EU region: export NETRA_OTLP_ENDPOINT="https://api.eu.getnetra.ai/telemetry"
export NETRA_API_KEY="your-api-key-here"
```

### Basic Setup

Initialize the Netra SDK at the start of your application:

```python
import os

from netra import Netra
from netra.instrumentation.instruments import InstrumentSet

# Initialize with default settings (reads NETRA_OTLP_ENDPOINT and NETRA_API_KEY from the environment)
Netra.init(app_name="Your application name", instruments={InstrumentSet.OPENAI, InstrumentSet.ANTHROPIC})

# Or with custom configuration
headers = f"x-api-key={os.environ['NETRA_API_KEY']}"
Netra.init(
    app_name="Your application name",
    headers=headers,
    trace_content=True,
    environment="Your Application environment",
    instruments={InstrumentSet.OPENAI, InstrumentSet.ANTHROPIC},
)
```

### 🎯 Decorators for Easy Instrumentation

Use decorators to automatically trace your functions and classes:

```python
from netra.decorators import workflow, agent, task, span

@workflow
def data_processing_workflow(data):
    """Main workflow for processing data"""
    cleaned_data = clean_data(data)
    return analyze_data(cleaned_data)

@agent
def ai_assistant(query):
    """AI agent that processes user queries"""
    return generate_response(query)

@task
def data_validation_task(data):
    """Task for validating input data"""
    return validate_schema(data)

@span
def data_processing_span(data):
    """Span for processing data"""
    return process_data(data)

# Works with async functions too
@workflow(name="Async Data Pipeline")
async def async_workflow(data):
    result = await process_data_async(data)
    return result

# Apply to classes to instrument all methods
@agent
class CustomerSupportAgent:
    def handle_query(self, query):
        return self.process_query(query)

    def escalate_issue(self, issue):
        return self.forward_to_human(issue)

@task
async def async_task(data):
    """Task for processing data"""
    return await process_data_async(data)

@span
async def async_span(data):
    """Span for processing data"""
    return await process_data_async(data)
```

## 🔍 Supported Instrumentations

### 🤖 LLM Providers

- **OpenAI** - GPT models and completions API
- **Anthropic Claude** - Claude 3 models and messaging API
- **Cohere** - Command models and generation API
- **Google GenAI (Gemini)** - Gemini Pro and other Google AI models
- **Mistral AI** - Mistral models and chat completions
- **Aleph Alpha** - Advanced European AI models
- **AWS Bedrock** - Amazon's managed AI service
- **Groq** - High-performance AI inference
- **Ollama** - Local LLM deployment and management
- **Replicate** - Cloud-based model hosting platform
- **Together AI** - Collaborative AI platform
- **Transformers** - Hugging Face transformers library
- **TypeSafe (Jev)** - Jev `system_one` calls via the `typesafe-sdk` client, including `jev` and `jevlang`
- **Vertex AI** - Google Cloud AI platform
- **Watson X** - IBM's enterprise AI platform

### 💾 Vector Databases

- **Weaviate** - Open-source vector database with GraphQL
- **Qdrant** - High-performance vector similarity search
- **Pinecone** - Managed vector database service
- **Chroma** - Open-source embedding database
- **LanceDB** - Fast vector database for AI applications
- **Marqo** - Tensor-based search engine
- **Milvus** - Open-source vector database at scale
- **Redis** - Vector search with Redis Stack

### 🌐 HTTP Clients & Web Frameworks

- **HTTPX** - Modern async HTTP client
- **AIOHTTP** - Asynchronous HTTP client/server
- **FastAPI** - Modern web framework for APIs
- **Requests** - Popular HTTP library for Python
- **Django** - High-level Python web framework
- **Flask** - Lightweight WSGI web application framework
- **Falcon** - High-performance Python web framework
- **Starlette** - Lightweight ASGI framework/toolkit
- **Tornado** - Asynchronous networking library and web framework
- **gRPC** - High-performance, open-source universal RPC framework
- **Urllib** - Standard Python HTTP client library
- **Urllib3** - Powerful, user-friendly HTTP client for Python

### 🗄️ Database Clients

- **PyMySQL** - Pure Python MySQL client
- **Redis** - In-memory data structure store
- **SQLAlchemy** - SQL toolkit and Object-Relational Mapper
- **Psycopg** - Modern PostgreSQL database adapter for Python
- **Pymongo** - Python driver for MongoDB
- **Cassandra** - Distributed NoSQL database
- **PyMSSQL** - Simple Microsoft SQL Server client
- **MySQL Connector** - Official MySQL driver
- **Sqlite3** - Built-in SQL database engine
- **Aiopg** - Asynchronous PostgreSQL client
- **Asyncpg** - Fast asynchronous PostgreSQL client
- **Pymemcache** - Comprehensive Memcached client
- **Tortoise ORM** - Easy-to-use asyncio ORM

### 📨 Messaging & Task Queues

- **Celery** - Distributed task queue
- **Pika** - Pure-Python implementation of the AMQP 0-9-1 protocol
- **AIO Pika** - Asynchronous AMQP client
- **Kafka-Python** - Python client for Apache Kafka
- **AIOKafka** - Asynchronous Python client for Kafka
- **Confluent-Kafka** - Confluent's Python client for Apache Kafka
- **Boto3 SQS** - Amazon SQS client via Boto3

### 🔧 AI Frameworks & Orchestration

- **LangChain** - Framework for developing LLM applications
- **LangGraph** - Modern framework for LLM applications
- **LlamaIndex** - Data framework for LLM applications
- **Haystack** - End-to-end NLP framework
- **CrewAI** - Multi-agent AI systems
- **Pydantic AI** - AI model communication standard
- **MCP (Model Context Protocol)** - AI model communication standard
- **LiteLLM** - LLM provider agnostic client
- **OpenAI Codex** - Codex agent turns, model requests and tool calls via the `openai-codex` SDK

### When a Library Can't Be Traced

If a library is installed in a version that Netra doesn't support, or its instrumentation fails to start, your application keeps running and Netra logs one message per process through the `netra.notice` logger, for example:

```text
Netra does not trace COHEREAI: cohere 9.0.0 is installed, but Netra supports cohere >=5.8.0, <8
```

This covers the instrumentations that Netra implements itself, not the ones it takes from other packages. To stop the message for a library you don't want traced, leave it out with `Netra.init(block_instruments={InstrumentSet.COHEREAI})`.

Some calls of a supported library are not traced, without a message:

- **Cartesia websockets** - Each text-to-speech request has a span. Requests that share a `context_id`, such as the pieces sent with `context().push()`, share one span with all their text. It ends when Cartesia has sent all audio of the context, so read the audio with the library's own methods. If you read it with `recv_bytes()` and parse it yourself, the span ends with the connection and is marked cancelled. Speech-to-text websockets are traced only in the releases without `cartesia.resources`.


## 📊 Context and Event Logging

Track user sessions and add custom context:

```python
from netra import Netra
from netra.instrumentation.instruments import InstrumentSet

# Initialize SDK
Netra.init(app_name="My App", instruments={InstrumentSet.OPENAI})

# Set session identification
Netra.set_session_id("unique-session-id")
Netra.set_user_id("user-123")
Netra.set_tenant_id("tenant-456")

# Add custom context attributes
Netra.set_custom_attributes(key="customer_tier", value="premium")
Netra.set_custom_attributes(key="region", value="us-east")

# Record custom events
Netra.set_custom_event(event_name="user_feedback", attributes={
    "rating": 5,
    "comment": "Great response!",
    "timestamp": "2024-01-15T10:30:00Z"
})

# Custom events for business metrics
Netra.set_custom_event(event_name="conversion", attributes={
    "type": "subscription",
    "plan": "premium",
    "value": 99.99
})
```

### Background workers and queue consumers

Identifiers set with `set_session_id`, `set_user_id` and `set_tenant_id` apply to all subsequent spans in the current thread or asyncio task. They remain in effect until the enclosing span or decorated function exits or, if there is none, for the lifetime of the thread or task.

In workers that process multiple jobs on the same thread or task, identifiers from one job can therefore be attributed to the next. A job that does not set its own identifiers is recorded under the previous job's user and tenant.

To isolate jobs, wrap each one in `Netra.session_scope()`. When the block exits, the context in effect before the block is restored, discarding any identifiers set within it:

```python
Netra.clear_session_context()  # drop ids inherited from whatever started this worker

while True:
    job = queue.get()
    with Netra.session_scope(user_id=job.user_id, tenant_id=job.tenant_id):
        handle(job)
```

A worker thread or asyncio task started while handling a request inherits that request's identifiers, so clear them once before the loop. This also removes a tenant set at startup; if you need it, set it again after the clear.

For each argument of `session_scope()`:

- `None` (or leaving it out) keeps the identifier in effect outside the block.
- `""` removes the identifier for the block. A value that is not a string does the same and logs an error.

If the job sets its own identifiers, `session_scope()` can be used without arguments as an isolation boundary:

```python
Netra.clear_session_context()

while True:
    job = queue.get()
    with Netra.session_scope():
        handle(job)  # may call Netra.set_user_id(...) inside
```

Use `session_scope()` in a `with` statement, not as a decorator on async or generator functions, where it has no effect. Don't `yield` from inside the block: the identifiers can leak to the code consuming the generator.

Where the processing loop cannot be restructured, call `Netra.clear_session_context()` at the start of each job, before the job's span opens. If you call it inside a span, decorated function or scope, the old identifiers come back when that exits.

## 🔄 Custom Span Tracking

Use the custom span tracking utility to track external API calls with detailed observability:

```python
from netra import Netra, UsageModel

# Start a new span
with Netra.start_span("image_generation") as span:
    # Set span attributes
    span.set_prompt("A beautiful sunset over mountains")
    span.set_negative_prompt("blurry, low quality")
    span.set_model("dall-e-3")
    span.set_llm_system("openai")

    # Set usage data with UsageModel
    usage_data = [
        UsageModel(
            model="dall-e-3",
            usage_type="image_generation",
            units_used=1,
            cost_in_usd=0.02
        )
    ]
    span.set_usage(usage_data)

    # Your API calls here
    # ...

    # Set custom attributes
    span.set_attribute("custom_key", "custom_value")

    # Add events
    span.add_event("generation_started", {"step": "1", "status": "processing"})
    span.add_event("processing_completed", {"step": "rendering"})

    # Get the current active open telemetry span
    current_span = span.get_current_span()

    # Track database operations and other actions
    action = ActionModel(
        start_time="1753857049844249088",  # timestamp in nanoseconds
        action="DB",
        action_type="INSERT",
        affected_records=[
            {"record_id": "user_123", "record_type": "user"},
            {"record_id": "profile_456", "record_type": "profile"}
        ],
        metadata={
            "table": "users",
            "operation_id": "tx_789",
            "duration_ms": "45"
        },
        success=True
    )
    span.set_action([action])

    # Record API calls
    api_action = ActionModel(
        start_time="1753857049844249088",  # timestamp in nanoseconds
        action="API",
        action_type="CALL",
        metadata={
            "endpoint": "/api/v1/process",
            "method": "POST",
            "status_code": 200,
            "duration_ms": "120"
        },
        success=True
    )
    span.set_action([api_action])
```

### Action Tracking Schema

Action tracking follows this schema:

```python
[
    {
        "start_time": str,            # Start time of the action in nanoseconds
        "action": str,                # Type of action (e.g., "DB", "API", "CACHE")
        "action_type": str,           # Action subtype (e.g., "INSERT", "SELECT", "CALL")
        "affected_records": [         # Optional: List of records affected
            {
                "record_id": str,     # ID of the affected record
                "record_type": str    # Type of the record
            }
        ],
        "metadata": Dict[str, str],   # Additional metadata as key-value pairs
        "success": bool              # Whether the action succeeded
    }
]
```

## 📋 Prompt Management

Fetch managed prompt versions from Netra via `Netra.prompts`. Caching is opt-in and disabled by default. Default TTL is **60 seconds** (`PROMPT_CACHE_TTL_SECONDS`); override per call with `cache_ttl`.

```python
from netra import Netra
from netra.instrumentation.instruments import InstrumentSet

Netra.init(
    app_name="My App",
    instruments={InstrumentSet.OPENAI},
)

# Fetch a prompt (calls the API on every request by default)
prompt = Netra.prompts.get_prompt("my-prompt", label="production")

# Opt in to in-memory caching to reduce API calls (default TTL: 60s)
prompt = Netra.prompts.get_prompt("my-prompt", label="production", use_cache=True)

# Override TTL for a single call (seconds)
prompt = Netra.prompts.get_prompt("my-prompt", use_cache=True, cache_ttl=300)

# Clear cached entries after updating a prompt
Netra.prompts.clear_cache()
```

### Linking prompts to traces

`get_prompt` tags the span that is current at the call with the prompt's identity in the `netra.prompt.identity` attribute (a JSON array with one object per prompt, each holding `id`, `version`, and, when present, `name` and `label`; a span that touches several prompts lists all of them). To tag every span started inside a block, wrap your LLM calls in `use_prompt`:

```python
prompt = Netra.prompts.get_prompt("my-prompt", label="production")

with Netra.prompts.use_prompt(prompt):
    client.chat.completions.create(model="gpt-4o", messages=prompt["messages"])
```

- In test runs and multi-turn simulations, the root span (`TestRun.<name>` / each turn's span) is tagged with the prompt the agent fetched or used during the task, with no wrapping needed. If several prompts are used in one task, all of them are listed.
- Pass the value returned by `get_prompt` as-is. A failed fetch (empty result) links nothing and does not raise.
- Spans in `threading.Thread`, `Timer` and `ThreadPoolExecutor` workers are linked while Netra's threading instrumentation is enabled (the default). With it disabled, only `asyncio` tasks inherit the prompt.
- Requires a Netra backend that returns prompt identity from `get_prompt`; older backends link nothing.

Caching notes:

- `use_cache` defaults to `False`; enable it per call when you want caching.
- Default TTL is the module constant `PROMPT_CACHE_TTL_SECONDS` (60); override with `cache_ttl`.
- Cache keys are scoped by prompt `name` and `label`.
- Empty or failed responses are not stored in the cache.
- The prompt cache is cleared automatically when `Netra.shutdown()` is called.

## 💰 Model Pricing

Fetch model details and pricing for your project via `Netra.models`. Caching is opt-in and disabled by default. Default TTL is **300 seconds** (`MODEL_PRICING_CACHE_TTL_SECONDS`); override per call with `cache_ttl`.

```python
from netra import Netra
from netra.instrumentation.instruments import InstrumentSet

Netra.init(
    app_name="My App",
    instruments={InstrumentSet.OPENAI},
)

# Fetch all model pricing (calls the API on every request by default)
models = Netra.models.get_model_pricing()

# Fetch pricing for a specific model
models = Netra.models.get_model_pricing(name="gpt-4o")

# Opt in to in-memory caching to reduce API calls (default TTL: 300s)
models = Netra.models.get_model_pricing(use_cache=True)

# Override TTL for a single call (seconds)
models = Netra.models.get_model_pricing(use_cache=True, cache_ttl=600)

# Clear cached entries after pricing updates
Netra.models.clear_cache()
```

Caching notes:

- `use_cache` defaults to `False`; enable it per call when you want caching.
- Default TTL is the module constant `MODEL_PRICING_CACHE_TTL_SECONDS` (300); override with `cache_ttl`.
- Cache keys are scoped by model `name` (or `"all"` when no name is passed).
- Empty or failed responses are not stored in the cache.
- When `use_cache` is `True`, do not mutate the returned list or nested dicts — the same objects may be served on later cache hits.
- The model pricing cache is cleared automatically when `Netra.shutdown()` is called.

## 🔧 Advanced Configuration

### Environment Variables

Netra SDK can be configured using the following environment variables:

#### Netra-specific Variables

| Variable Name | Description | Default |
|---------------|-------------|---------|
| `NETRA_APP_NAME` | Logical name for your service | Falls back to `OTEL_SERVICE_NAME` or `llm_tracing_service` |
| `NETRA_OTLP_ENDPOINT` | URL for OTLP collector. Required to send traces to Netra: `https://api.getnetra.ai/telemetry` (US) or `https://api.eu.getnetra.ai/telemetry` (EU) | Falls back to `OTEL_EXPORTER_OTLP_ENDPOINT`; if neither is set, spans are printed to the console |
| `NETRA_API_KEY` | API key for authentication | `None` |
| `NETRA_HEADERS` | Additional headers in W3C Correlation-Context format, `name=value,name=value`. URL-encode special characters in values, for example `authorization=Bearer%20<token>`; other entries are ignored with a message | `None` |
| `NETRA_DISABLE_BATCH` | Disable batch span processor (`true`/`false`) | `false` |
| `NETRA_TRACE_CONTENT` | Whether to record content such as prompts, replies, function inputs and outputs, HTTP bodies, SQL and call audio (`true`/`false`). See [Turning Content Capture Off](#turning-content-capture-off) | `true` |
| `NETRA_AUDIO_CAPTURE` | Send LiveKit call audio to Netra (`true`/`false`). `false` turns off only the audio and keeps transcripts. `true` does not bring audio back when `NETRA_TRACE_CONTENT` is `false` | `true` |
| `NETRA_REDACT_HEADERS` | Comma-separated extra names to redact in HTTP headers and URL query parameters, on top of the built-in rules. See [Secrets Are Always Redacted](#secrets-are-always-redacted) | `None` |
| `NETRA_ENV` | Deployment environment (e.g., `prod`, `staging`, `dev`) | `local` |
| `NETRA_RESOURCE_ATTRS` | JSON string of custom resource attributes | `{}` |
| `NETRA_PROPAGATE_BAGGAGE_HOSTS` | Comma-separated hosts (subdomains included) that may receive session, user and tenant ids and custom attributes in the `baggage` header of outgoing requests. Other hosts get no `baggage` header at all | Empty (sent to no host) |
| `NETRA_TRUST_INBOUND_BAGGAGE` | Accept session, user and tenant ids and custom attributes from the `baggage` header of incoming requests (`true`/`false`). Turn it on only for services that untrusted clients can't reach, because any caller can then choose these values. Values your app has already set are kept | `false` |

If you use custom OpenTelemetry propagators, configure them before calling `Netra.init()`. The baggage rules above may not apply to a propagator set afterwards.

#### Standard OpenTelemetry Variables

| Variable Name | Description | Used When |
|---------------|-------------|-----------|
| `OTEL_SERVICE_NAME` | Logical name for your service | When `NETRA_APP_NAME` is not set |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | URL for OTLP collector | When `NETRA_OTLP_ENDPOINT` is not set |
| `OTEL_EXPORTER_OTLP_HEADERS` | Additional headers for OTLP exporter | When `NETRA_HEADERS` is not set |
| `OTEL_RESOURCE_ATTRIBUTES` | Additional resource attributes | When `NETRA_RESOURCE_ATTRS` is not set |

### Turning Content Capture Off

Set `NETRA_TRACE_CONTENT=false` or call `Netra.init(trace_content=False)` to keep private content out of your traces:

| Not recorded | Still recorded |
|---|---|
| Prompts, replies, instructions and transcripts, including the words matched by Bedrock guardrails | Model, token counts, cost, timings, finish reasons, ids, and the metadata your application attaches to a run (LangChain, Pydantic AI, Haystack) |
| Inputs and outputs of decorated functions | Function, agent and tool names |
| Tool-call arguments and results | Tool definitions and stop sequences |
| HTTP bodies and headers inside `input` / `output` | HTTP method, status code, host and path |
| URL query strings | The rest of the URL. Private values in the path are still sent |
| SQL text and SQL parameters | Database system, name and operation |
| Documents, metadata, vectors and filters in vector database calls and Redis searches | Result ids, distances, scores and counts |
| CrewAI goals, backstories, task descriptions and results. Task spans are named `crewai.task` instead of after the description | CrewAI agent roles, crew names, settings and usage. Kickoff inputs used inside a role are still sent |
| Command-line arguments (Click) | Command name and exit code |
| LiveKit call audio | LiveKit timing and usage |
| Values passed to `set_input`, `set_output`, `add_conversation`, `set_prompt` | Custom attributes and custom events, unless they use a key the SDK reserves for content, such as `input` or a key starting with `crewai.`, `weaviate.`, `db.weaviate.`, `redis.search.`, `haystack.`, `mistral_ai.`, `gcp.vertex.agent.`, `adk.experimental.` or `adk.fn.` |
| | Error messages and stack traces. **An error that quotes user data, SQL or a full URL still sends it** |

This includes spans that a library writes with its own OpenTelemetry code, such as Google ADK, Haystack, the Mistral client, Pydantic AI, LiteLLM and CrewAI's usage telemetry.

On spans that Pydantic AI creates, an unknown attribute whose key has no dot is treated as content, because each release adds such keys. An attribute your code sets there through OpenTelemetry directly is kept if its key has a dot, such as `shop.order_id`. Attributes set with `Netra.set_custom_attributes` are always kept.

Because CrewAI task spans are named `crewai.task` while the setting is off, `blocked_spans` patterns that match a task description no longer match.

If your application registers its own span exporter on a `TracerProvider` before calling `Netra.init()`, that exporter receives spans before the content is removed.

The setting covers traces and call audio, not metrics. If you turn metrics on, the Bedrock guardrail metric still includes the words a guardrail matched.

### Secrets Are Always Redacted

Whatever `trace_content` is set to, Netra removes credentials before spans leave your process:

- **HTTP headers**: `Authorization`, `Cookie`, `Set-Cookie`, `X-API-Key` and any header whose name contains a credential word such as `key`, `token`, `secret`, `password`, `signature` or `credential` (`X-Goog-Api-Key`, `X-Session-Token`) are recorded as `[REDACTED]`.
- **URLs**: `user:password@` is replaced with `REDACTED:REDACTED@`, and the values of query parameters whose names look like credentials (`api_key`, `access_token`, `code`, `sig`) are recorded as `REDACTED`. This includes URLs in headers such as `Location` and `Referer`.
- **DSPy**: language model objects are recorded as their model name only, and the values of arguments such as `api_key`, `api_base` and `headers` are recorded as `[REDACTED]`.

Names that only look like credentials, such as `Idempotency-Key`, `X-RateLimit-Remaining-Tokens`, `Cache-Key` and `page_token`, are kept. To redact more headers and query parameters, or one of these, list the names in `NETRA_REDACT_HEADERS`.

The rules go by name, so a secret under another name, in a request body or in a URL path is still recorded.

If `NETRA_API_KEY` has surrounding whitespace or a trailing newline (common with Kubernetes secrets and `.env` files), it is trimmed. A key that contains other control characters is ignored with a message, and spans are sent unauthenticated.

### Configuration Precedence

Configuration values are resolved in the following order (highest to lowest precedence):

1. **Code Parameters**: Values passed directly to `Netra.init()`
2. **Netra Environment Variables**: `NETRA_*` variables
3. **OpenTelemetry Environment Variables**: Standard `OTEL_*` variables
4. **Default Values**: Fallback values defined in the SDK

This allows you to:
- **🔄 Vendor Agnostic**: Switch between observability platforms without code changes
- **📊 Standard Format**: Consistent telemetry data across all tools
- **🔧 Flexible Integration**: Works with existing observability infrastructure
- **🚀 Future Proof**: Built on industry-standard protocols
- **📈 Rich Ecosystem**: Leverage the entire OpenTelemetry ecosystem

## 🧪 Tests

Our test suite is built on `pytest` and is designed to ensure the reliability and stability of the Netra SDK. We follow comprehensive testing standards, including unit, integration, and thread-safety tests.

### Running Tests

To run the complete test suite, use the following command from the root of the project:

```bash
poetry run pytest
```


### Run Specific Test File
To run a specific test file, use the following command from the root of the project:
```bash
poetry run pytest tests/test_netra_init.py
```

### Test Coverage

To generate a test coverage report, you can run:

```bash
poetry run pytest --cov=netra --cov-report=html
```

This will create an `htmlcov` directory with a detailed report.

### Running Specific Test Categories

Tests are organized using `pytest` markers. You can run specific categories of tests as follows:

```bash
# Run only unit tests (default)
poetry run pytest -m unit

# Run only integration tests
poetry run pytest -m integration

# Run only thread-safety tests
poetry run pytest -m thread_safety
```

For more detailed information on our testing strategy, fixtures, and best practices, please refer to the `README.md` file in the `tests` directory.



## 🛠️ Development Setup

To set up your development environment for the Netra SDK, run the provided setup script:

```bash
./setup_dev.sh
```

This script will:

1. Install all Python dependencies in development mode
2. Set up pre-commit hooks for code quality
3. Configure commit message formatting

### Manual Setup

If you prefer to set up manually:

```bash
# Install dependencies
pip install -e ".[dev,test]"

# Install pre-commit hooks
pip install pre-commit
pre-commit install --install-hooks
pre-commit install --hook-type commit-msg
pre-commit install --hook-type pre-push
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for detailed information on how to contribute to the project, including development setup, testing, and our commit message format.

---
