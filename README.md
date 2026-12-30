# Multimodal Graph-RAG Document Chatbot

A modular Python foundation for a multimodal Graph-RAG document chatbot.

## Project Structure

```text
.
|-- AGENTS.md                # Shared instructions for AI coding agents
|-- README.md                # Human-facing overview and setup
|-- pyproject.toml           # Dependencies, pytest, and ruff config
|-- .env.example             # Safe environment variable template
|-- .gitignore               # Ignores .env, venvs, caches, and local data
|-- .agents/
|   |-- hooks.json           # Antigravity PreToolUse security hook config
|   `-- scripts/
|       `-- safety_hook.py   # Blocks git, deletions, DB ops, secrets, and escapes
|-- data/
|   |-- raw/                 # Uploaded source documents (PDF, images, tables)
|   `-- processed/           # Extracted chunks, graph data, and metadata
|-- src/
|   `-- chatbot/
|       |-- __init__.py
|       |-- main.py          # FastAPI application entry point
|       |-- config.py        # Environment-based settings
|       |-- logging.py       # Logging configuration
|       |-- api/
|       |   |-- __init__.py
|       |   `-- routes.py    # /api/v1/chat (guarded) and /api/v1/ingest stubs
|       |-- schemas/
|       |   |-- __init__.py
|       |   `-- models.py    # Shared Pydantic request/response models
|       |-- guardrails/
|       |   |-- __init__.py
|       |   |-- input_guard.py   # Query validation and prompt-injection checks
|       |   |-- upload_guard.py  # Filename, extension, size, and path checks
|       |   `-- output_guard.py  # Secret, token, and PII redaction
|       |-- ingestion/
|       |   `-- __init__.py  # Multimodal parsing and chunking pipeline
|       |-- graph/
|       |   `-- __init__.py  # Entity/relation extraction and graph store
|       |-- retrieval/
|       |   `-- __init__.py  # Hybrid vector and graph retrieval
|       `-- llm/
|           `-- __init__.py  # LLM and VLM provider adapters
`-- tests/
    |-- __init__.py
    |-- test_health.py       # Basic smoke tests
    `-- test_guardrails.py   # App-level guardrail unit tests
```

## Quick Start

Using `uv`:

```bash
uv sync
cp .env.example .env
uv run uvicorn chatbot.main:app --reload
```

Run tests:

```bash
uv run pytest
```

## Health Check

```text
GET /health
```

## Next Steps

1. Add document, image, and table ingestion in `src/chatbot/ingestion/` and wire `upload_guard.py` into `POST /api/v1/ingest`.
2. Connect graph store, vector store, and LLM providers.
3. Wire `output_guard.py` (`redact_sensitive_output`) into `POST /api/v1/chat` once RAG responses are live.
