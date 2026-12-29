"""Automated retrieval evaluation harness across dense, bm25, hybrid_rrf, and hybrid_rerank."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import EVAL_DATASET_PATH
from .retrieval import HybridRetriever, RetrievalMode

MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid_rrf", "hybrid_rerank")


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def evaluate_mode(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict[str, Any]:
    r1 = r3 = r5 = sec_r1 = sec_r3 = 0
    mrr_sum = 0.0
    kw_cov_sum = 0.0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for item in dataset:
        q = item["question"]
        expected_doc = item["expected_doc"]
        expected_section = item.get("expected_section")
        expected_kws = [k.lower() for k in item.get("expected_keywords", [])]

        hits, lat_ms = retriever.retrieve(q, mode=mode, top_k=top_k)
        latencies.append(lat_ms)

        filenames = [h.chunk.filename for h in hits]
        sections = [h.chunk.section for h in hits]
        rank = None
        for idx, fn in enumerate(filenames, start=1):
            if fn == expected_doc:
                rank = idx
                break

        sec_rank = None
        if expected_section:
            for idx, (fn, sec) in enumerate(zip(filenames, sections), start=1):
                if fn == expected_doc and sec == expected_section:
                    sec_rank = idx
                    break
            if sec_rank == 1:
                sec_r1 += 1
            if sec_rank is not None and sec_rank <= 3:
                sec_r3 += 1

        if rank == 1:
            r1 += 1
        if rank is not None and rank <= 3:
            r3 += 1
        if rank is not None and rank <= 5:
            r5 += 1
        if rank is not None:
            mrr_sum += 1.0 / rank

        joined = " ".join(h.chunk.text.lower() for h in hits)
        kw_hit = (sum(1 for kw in expected_kws if kw in joined) / len(expected_kws)) if expected_kws else 1.0
        kw_cov_sum += kw_hit

        details.append(
            {
                "id": item.get("id", q[:24]),
                "question": q,
                "expected_doc": expected_doc,
                "expected_section": expected_section,
                "found_rank": rank,
                "section_rank": sec_rank,
                "top_doc": filenames[0] if filenames else None,
                "top_section": sections[0] if sections else None,
                "keyword_coverage": round(kw_hit, 3),
                "latency_ms": round(lat_ms, 2),
            }
        )

    n = max(len(dataset), 1)
    avg_lat = sum(latencies) / n
    return {
        "mode": mode,
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "section_recall_at_1": round(sec_r1 / n, 4),
        "section_recall_at_3": round(sec_r3 / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "keyword_coverage_at_5": round(kw_cov_sum / n, 4),
        "avg_latency_ms": round(avg_lat, 2),
        "num_queries": len(dataset),
        "details": details,
    }


def run_benchmark(
    retriever: HybridRetriever,
    dataset_path: Path = EVAL_DATASET_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    dataset = load_eval_dataset(dataset_path)
    summary: dict[str, Any] = {}
    for mode in MODES:
        res = evaluate_mode(retriever, dataset, mode=mode, top_k=top_k)
        summary[mode] = res

    best_mode = max(
        MODES,
        key=lambda m: (
            summary[m]["section_recall_at_1"],
            summary[m]["mrr"],
            summary[m]["keyword_coverage_at_5"],
            -summary[m]["avg_latency_ms"],
        ),
    )
    return {
        "embedder": retriever.embedder_name,
        "dataset_size": len(dataset),
        "top_k": top_k,
        "best_mode": best_mode,
        "modes": summary,
    }
