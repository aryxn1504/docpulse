"""Comprehensive unit and API integration tests for DocPulse."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.eval import run_benchmark
from app.generation import compute_grounding_metrics, synthesize_answer
from app.ingestion import chunk_document, sliding_window_words
from app.main import app
from app.retrieval import BM25Index, HybridRetriever, reciprocal_rank_fusion


def test_sliding_window_overlap():
    text = " ".join(f"w{i}" for i in range(50))
    chunks = sliding_window_words(text, chunk_size=20, overlap=5)
    assert len(chunks) == 3
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]


def test_chunk_document_preserves_headings():
    md = b"# Intro\nSome intro text about APIs.\n\n## Caching\nRedis TTL helps prevent stampedes."
    doc_id, chunks = chunk_document("sample.md", md)
    assert doc_id.startswith("doc_")
    assert len(chunks) == 2
    assert chunks[0].section == "Intro"
    assert chunks[1].section == "Caching"


def test_bm25_prefers_exact_match():
    bm25 = BM25Index()
    bm25.fit([
        "Redis sorted sets ZSET implement sliding window HTTP 429 rate limiting",
        "PostgreSQL HNSW index supports fast approximate nearest neighbor vectors",
        "Docker multi stage builds keep container images small",
    ])
    scores = bm25.score_all("HTTP 429 ZSET rate limit")
    assert scores.argmax() == 0
    assert scores[0] > scores[1]


def test_rrf_combines_rankings():
    import numpy as np

    bm25 = np.array([10.0, 2.0, 0.0], dtype=np.float32)
    dense = np.array([0.8, 0.9, 0.1], dtype=np.float32)
    fused = reciprocal_rank_fusion(bm25, dense, k=60)
    assert fused[0] > fused[2]
    assert fused[1] > fused[2]


def test_citation_grounding_metrics():
    _, chunks = chunk_document("doc.md", b"# Test\nHNSW delivers higher recall per millisecond than IVFFlat.")
    retriever = HybridRetriever(embedder_mode="tfidf")
    retriever.rebuild(chunks)
    hits, _ = retriever.retrieve("HNSW recall", mode="hybrid_rerank", top_k=1)
    gen = synthesize_answer("Compare HNSW and IVFFlat recall", hits)
    assert "[1]" in gen["answer"]
    metrics = compute_grounding_metrics("HNSW gives higher recall [1] [99].", hits)
    assert metrics["citations_used"] == [1]
    assert metrics["invalid_citations"] == [99]


def test_benchmark_runs_all_four_modes():
    corpus_dir = Path(__file__).resolve().parent.parent / "sample_corpus"
    all_chunks = []
    for fp in sorted(corpus_dir.iterdir()):
        _, chunks = chunk_document(fp.name, fp.read_bytes())
        all_chunks.extend(chunks)

    retriever = HybridRetriever(embedder_mode="tfidf")
    retriever.rebuild(all_chunks)
    results = run_benchmark(retriever)
    assert results["dataset_size"] == 20
    for mode in ("dense", "bm25", "hybrid_rrf", "hybrid_rerank"):
        assert mode in results["modes"]
        m = results["modes"][mode]
        assert 0.0 <= m["recall_at_5"] <= 1.0
        assert 0.0 <= m["mrr"] <= 1.0
    assert results["modes"]["hybrid_rerank"]["recall_at_5"] >= 0.85


def test_api_end_to_end():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["document_count"] >= 6

        # Ingest custom text doc
        ing = client.post(
            "/api/documents/text",
            json={
                "filename": "temp_notes.md",
                "content": "# Custom Topic\nQuantumBananaX42 is the secret codename for the release benchmark.",
            },
        )
        assert ing.status_code == 200
        doc_id = ing.json()["document"]["doc_id"]

        # Query finds custom doc with citation
        q = client.post(
            "/api/query",
            json={"question": "What is QuantumBananaX42?", "mode": "hybrid_rerank", "top_k": 3},
        )
        assert q.status_code == 200
        body = q.json()
        assert body["citation_count"] >= 1
        assert body["sources"][0]["filename"] == "temp_notes.md"

        # Cleanup custom doc
        d = client.delete(f"/api/documents/{doc_id}")
        assert d.status_code == 200

        # Invalid extension rejected
        bad = client.post(
            "/api/documents/ingest",
            files={"file": ("malware.exe", b"nope", "application/octet-stream")},
        )
        assert bad.status_code == 400

        # Benchmark endpoint works
        ev = client.post("/api/eval/run")
        assert ev.status_code == 200
        assert "best_mode" in ev.json()
