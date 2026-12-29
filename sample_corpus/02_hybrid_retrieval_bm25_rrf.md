# Hybrid Retrieval, BM25 & Reciprocal Rank Fusion

## Why Lexical Retrieval Still Matters
Dense embedding models capture paraphrases and broad semantic similarity, yet they frequently miss exact identifiers, HTTP status codes, environment variable names, error strings, and rare technical acronyms. Sparse lexical algorithms like BM25Okapi score exact term matches with inverse document frequency weighting and length normalization parameters (typically k1=1.5 and b=0.75).

## Combining Rankings with RRF
Because BM25 scores are unbounded floats while cosine similarity lies in [-1, 1], naively adding raw scores causes one retriever to dominate. Reciprocal Rank Fusion (RRF) solves this scale mismatch by fusing only rank positions: for each document d, the fused score equals the sum of w / (k + rank(d)) across retrievers, where smoothing constant k is conventionally set to 60. RRF boosts chunks that appear consistently near the top of both lexical and dense lists.

## Second-Stage Reranking
A fast bi-encoder or hybrid stage optimizes recall by pulling a candidate pool of 12 to 50 chunks. A second-stage reranker—either a neural cross-encoder (such as ms-marco-MiniLM-L-6-v2) or a lightweight multi-signal scorer combining query-term coverage, exact bigram phrases, heading overlap, and term proximity—then optimizes precision at ranks 1 through 3, directly lifting MRR and answer faithfulness.

## Latency vs Accuracy Trade-offs
BM25 and TF-IDF/LSA scoring run in single-digit milliseconds on CPU for small and medium corpora. Adding a cross-encoder reranker over 20 candidate chunks improves top-1 precision significantly but adds 40 to 250 milliseconds on CPU unless batched or accelerated on GPU. Benchmarking all four modes side by side prevents unnecessary latency regressions.
