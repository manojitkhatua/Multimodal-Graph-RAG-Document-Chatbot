# Deployment

Docker deployment configuration for the Multimodal Graph-RAG Document Chatbot API.

## Build and Run

From the repository root:

```bash
docker compose -f deploy/compose.yaml up --build
```

Run in the background:

```bash
docker compose -f deploy/compose.yaml up --build -d
```

## Health Check

```bash
curl http://127.0.0.1:8000/health
```

## Stop

```bash
docker compose -f deploy/compose.yaml down
```

## Security Defaults

- Runs as non-root user (`appuser`).
- Uses `read_only: true` root filesystem with `/tmp` tmpfs and mounted `data/raw` + `data/processed`.
- Binds to `127.0.0.1:8000` by default.
- Excludes `.env`, `.agents/`, local data, and caches via root `.dockerignore`.
