# FastAPI Production Engineering Patterns

## Lifespan & Dependency Management
Modern FastAPI services use an async lifespan context manager instead of deprecated startup/shutdown event decorators to initialize database pools, load embedding models, and warm caches exactly once at boot. Injecting stores and retrievers through FastAPI dependencies keeps route handlers concise and enables effortless mocking inside pytest TestClient suites.

## Request Validation & Error Contracts
Pydantic v2 models enforce strict schema contracts on query bodies, bounds checks such as top_k between 1 and 10, and clean automatic OpenAPI documentation served at /docs. File-upload endpoints should validate extensions against an explicit allowlist, sanitize filenames with Path.name to defeat path traversal, enforce maximum payload sizes, and return deterministic HTTP 400 or 404 responses with structured detail messages.

## Async vs Blocking CPU Work
FastAPI runs async endpoints on a single asyncio event loop per worker. Running CPU-bound vectorization, PDF parsing, or PyTorch inference inside an async def route blocks concurrent requests; prefer synchronous def routes (which FastAPI dispatches to a threadpool) or offload heavy jobs to a worker queue such as Redis Streams or Celery.

## Security & Observability Basics
Production APIs require CORS allowlists rather than wildcard origins when credentials are sent, structured JSON logging with request correlation IDs, a lightweight /health endpoint verifying downstream readiness, and explicit upstream timeouts on every external LLM HTTP call so slow providers never exhaust worker threads.
