"""FastAPI application for DocPulse — Citation-Grounded Hybrid RAG Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from .config import CORPUS_DIR, EMBEDDER_MODE, EVAL_DATASET_PATH, FRONTEND_PATH
from .eval import run_benchmark
from .generation import synthesize_answer
from .ingestion import SUPPORTED_EXTENSIONS, chunk_document
from .retrieval import HybridRetriever, RetrievalMode
from .store import DocStore

store = DocStore()
retriever = HybridRetriever(embedder_mode=EMBEDDER_MODE)


def _sync_index() -> int:
    chunks = store.load_all_chunks()
    retriever.rebuild(chunks)
    return len(chunks)


def seed_sample_corpus_if_empty() -> int:
    """Auto-load sample technical docs on first boot so the demo works immediately."""
    if store.list_documents() or not CORPUS_DIR.exists():
        return _sync_index()
    for fp in sorted(CORPUS_DIR.iterdir()):
        if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc_id, chunks = chunk_document(fp.name, fp.read_bytes())
            store.upsert_document(doc_id, fp.name, chunks)
    return _sync_index()


@asynccontextmanager
async def lifespan(_: FastAPI):
    seed_sample_corpus_if_empty()
    yield


app = FastAPI(
    title="DocPulse — Hybrid RAG Engine & Eval API",
    description="Citation-grounded hybrid retrieval (BM25 + Dense Vector + RRF + Reranking) with automated evaluation metrics.",
    version="1.0.0",
    lifespan=lifespan,
)


class TextIngestRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=120, examples=["architecture_notes.md"])
    content: str = Field(..., min_length=10)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>DocPulse API is running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    docs = store.list_documents()
    return {
        "status": "ok",
        "embedder": retriever.embedder_name,
        "document_count": len(docs),
        "chunk_count": len(retriever.chunks),
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    docs = store.list_documents()
    return {"documents": docs, "total_chunks": len(retriever.chunks)}


@app.post("/api/documents/ingest")
async def ingest_file(file: UploadFile = File(...)) -> dict[str, Any]:
    filename = Path(file.filename or "uploaded.txt").name
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 10 MB limit.")
    try:
        doc_id, chunks = chunk_document(filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta = store.upsert_document(doc_id, filename, chunks)
    total_chunks = _sync_index()
    return {"document": meta, "total_chunks": total_chunks}


@app.post("/api/documents/text")
def ingest_text(payload: TextIngestRequest) -> dict[str, Any]:
    filename = Path(payload.filename).name
    if not Path(filename).suffix:
        filename += ".md"
    try:
        doc_id, chunks = chunk_document(filename, payload.content.encode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta = store.upsert_document(doc_id, filename, chunks)
    total_chunks = _sync_index()
    return {"document": meta, "total_chunks": total_chunks}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, Any]:
    deleted = store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    total_chunks = _sync_index()
    return {"deleted": doc_id, "total_chunks": total_chunks}


@app.post("/api/query")
def query_rag(payload: QueryRequest) -> dict[str, Any]:
    retrieved, latency_ms = retriever.retrieve(payload.question, mode=payload.mode, top_k=payload.top_k)
    gen = synthesize_answer(payload.question, retrieved)
    return {
        "question": payload.question,
        "mode": payload.mode,
        "embedder": retriever.embedder_name,
        "retrieval_latency_ms": round(latency_ms, 2),
        **gen,
        "sources": [
            {"citation": i, **item.to_dict()}
            for i, item in enumerate(retrieved, start=1)
        ],
    }


@app.post("/api/eval/run")
def execute_eval() -> dict[str, Any]:
    if not retriever.chunks:
        seed_sample_corpus_if_empty()
    if not EVAL_DATASET_PATH.exists():
        raise HTTPException(status_code=404, detail="Golden evaluation dataset not found.")
    results = run_benchmark(retriever, dataset_path=EVAL_DATASET_PATH, top_k=5)
    run_id = store.save_eval_run(results["embedder"], results["dataset_size"], results)
    return {"run_id": run_id, **results}


@app.get("/api/eval/latest")
def get_latest_eval() -> dict[str, Any]:
    latest = store.get_latest_eval_run()
    if not latest:
        return {"run_id": None, "message": "No evaluation run saved yet. POST /api/eval/run to benchmark."}
    return latest
