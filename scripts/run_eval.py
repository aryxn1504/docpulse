"""CLI runner to execute the DocPulse 20-query retrieval benchmark and print a Markdown table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.eval import MODES, run_benchmark
from app.ingestion import chunk_document
from app.retrieval import HybridRetriever


def main() -> None:
    chunks = []
    for fp in sorted((ROOT / "sample_corpus").iterdir()):
        if fp.is_file():
            _, cs = chunk_document(fp.name, fp.read_bytes())
            chunks.extend(cs)

    retriever = HybridRetriever()
    retriever.rebuild(chunks)
    res = run_benchmark(retriever, ROOT / "eval_dataset" / "golden_qa.json")

    out_path = ROOT / "eval_dataset" / "latest_benchmark.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"Embedder: {res['embedder']} | Chunks: {len(chunks)} | Queries: {res['dataset_size']} | Best: {res['best_mode']}\n")
    print("| Mode | Doc R@1 | Sec R@1 | Sec R@3 | MRR | KW Cov@5 | Avg Latency |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MODES:
        d = res["modes"][m]
        star = " ★" if m == res["best_mode"] else ""
        print(
            f"| `{m}`{star} | {d['recall_at_1']*100:.1f}% | {d['section_recall_at_1']*100:.1f}% | "
            f"{d['section_recall_at_3']*100:.1f}% | {d['mrr']:.3f} | {d['keyword_coverage_at_5']*100:.1f}% | "
            f"{d['avg_latency_ms']:.2f} ms |"
        )


if __name__ == "__main__":
    main()
