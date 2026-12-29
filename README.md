# DocPulse — Citation-Grounded Hybrid RAG Engine & Automated Evals

**Live Demo:** [https://docpulse-msoo.onrender.com/](https://docpulse-msoo.onrender.com/) · **API Docs:** [https://docpulse-msoo.onrender.com/docs](https://docpulse-msoo.onrender.com/docs)

A modular **Python + FastAPI** Retrieval-Augmented Generation (RAG) engine comparing **dense vector**, **BM25 lexical**, **Reciprocal Rank Fusion (RRF)**, and **multi-signal reranking** head-to-head with inline citation verification and an automated 20-query evaluation harness.

> Works 100% offline out of the box (SQLite + `scikit-learn` TF-IDF/SVD + BM25Okapi + extractive cited synthesis). Set `DOCPULSE_EMBEDDER=sbert` for neural `sentence-transformers` embeddings (`all-MiniLM-L6-v2` + optional `CrossEncoder` reranker), and optionally add `GROQ_API_KEY` or `GEMINI_API_KEY` for LLM answer synthesis.

## Architecture

```text
Document (PDF / MD / TXT / Code)
   └─▶ Heading-aware sliding-window chunker (140 words, 28-word overlap; strips empty headers)
          └─▶ SQLite persistent store (docs, chunks, eval runs)
                 ├─▶ BM25Okapi sparse index (k1=1.5, b=0.75)
                 └─▶ Dense vector index (TF-IDF+SVD offline OR all-MiniLM-L6-v2)
                        └─▶ Reciprocal Rank Fusion (k=60)
                               └─▶ Second-stage reranker (coverage + heading + phrase + proximity OR CrossEncoder)
                                      └─▶ Citation-grounded synthesizer ([1], [2]) + grounding post-check
```

## Measured Benchmark Results

Evaluated on `eval_dataset/golden_qa.json` (20 paraphrased technical queries across 6 overlapping backend/ML/DevOps docs, 24 content chunks) using `python scripts/run_eval.py`:

### 1. Neural Embeddings (`DOCPULSE_EMBEDDER=sbert` — `all-MiniLM-L6-v2`)*

| Mode | Doc R@1 | Sec R@1 | Sec R@3 | MRR | KW Cov@5 | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `dense` ★ | **100.0%** | **95.0%** | **100.0%** | **1.000** | **100.0%** | 31.32 ms |
| `bm25` | 85.0% | 85.0% | 95.0% | 0.925 | 95.0% | 17.63 ms |
| `hybrid_rrf` | 95.0% | 85.0% | 95.0% | 0.967 | 100.0% | 15.94 ms |
| `hybrid_rerank` | 90.0% | 90.0% | 100.0% | 0.950 | 100.0% | 46.66 ms |

### 2. Offline Baseline (`DOCPULSE_EMBEDDER=tfidf` — `tfidf-svd-offline`)

| Mode | Doc R@1 | Sec R@1 | Sec R@3 | MRR | KW Cov@5 | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `dense` ★ | **90.0%** | **90.0%** | **95.0%** | **0.950** | **95.0%** | 1.25 ms |
| `bm25` | 85.0% | 85.0% | 95.0% | 0.925 | 95.0% | 0.98 ms |
| `hybrid_rrf` | 85.0% | 85.0% | 95.0% | 0.925 | 95.0% | 1.12 ms |
| `hybrid_rerank` | **90.0%** | **90.0%** | **95.0%** | **0.950** | **95.0%** | 2.51 ms |

### Key Takeaways
- Switching the embedder from `tfidf-svd-offline` → **`all-MiniLM-L6-v2`** lifted `dense` **Doc R@1 from 90.0% → 100.0%**, **Sec R@1 from 90.0% → 95.0%**, **MRR from 0.950 → 1.000**, and **KW Cov@5 from 95.0% → 100.0%** — trading `1.25 ms` → `31.32 ms` average CPU latency.
- On paraphrased queries, `bm25` stayed at **85.0% Doc R@1 / 0.925 MRR**, highlighting the semantic recall gap that dense vectors close.
- *\*In the offline benchmark environment, `cross-encoder/ms-marco-MiniLM-L-6-v2` was not cached, so `hybrid_rerank` ran the deterministic multi-signal reranker fallback. Re-run with internet access to benchmark neural CrossEncoder reranking.*

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Built-in interactive RAG Workbench & Eval Dashboard |
| `GET` | `/health` | Service status, active embedder, doc & chunk counts |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents/ingest` | Upload PDF/MD/TXT/code file (sanitized, validated, max 10 MB) |
| `POST` | `/api/documents/text` | Ingest raw text/markdown JSON |
| `DELETE` | `/api/documents/{doc_id}` | Remove document and rebuild index |
| `POST` | `/api/query` | Run retrieval (`dense` / `bm25` / `hybrid_rrf` / `hybrid_rerank`), return cited answer + grounding metrics |
| `POST` | `/api/eval/run` | Execute 20-query benchmark across all 4 modes and persist run |
| `GET` | `/api/eval/latest` | Retrieve latest saved benchmark run |

Interactive OpenAPI docs are served automatically at `/docs`.

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` to ask questions, upload files, and run benchmarks live.

### Run Neural Benchmark & Tests

```bash
# Offline baseline
python scripts/run_eval.py

# Neural embeddings (requires sentence-transformers)
DOCPULSE_EMBEDDER=sbert python scripts/run_eval.py

# Automated test suite
pytest -v
```

### Run with Docker

```bash
docker compose up --build
```

## Limitations & Roadmap

- Uses SQLite + in-memory numpy/BM25 indices for zero-config local execution; next step is swapping `app/store.py` to PostgreSQL + `pgvector` (HNSW) for multi-tenant scale.
- Expand the golden eval dataset from 20 paraphrased QA items to 100+ queries including exact-identifier/error-code queries (where BM25 excels) and add LLM-as-a-judge faithfulness scoring.
