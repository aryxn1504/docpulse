# RAG Architecture & Citation Grounding

## Core Pipeline
A production Retrieval-Augmented Generation (RAG) system separates offline ingestion from online query serving. During ingestion, raw documents (PDF, Markdown, HTML, source code) are cleaned, split into overlapping semantic chunks, embedded into dense vectors, and indexed alongside inverted lexical terms. During querying, the retriever selects the top-k candidate chunks, optionally reranks them, and passes numbered context blocks into the synthesizer.

## Chunking Strategy
Chunk size directly trades off precision against surrounding context. Very small chunks (under 50 words) lose cross-sentence references and break multi-step explanations, while oversized chunks (over 500 words) dilute vector similarity and introduce irrelevant noise into the prompt window. A common starting baseline is 120 to 250 words with 15% to 20% sliding-window overlap and heading metadata preserved on every chunk.

## Citation Verification & Grounding
Hallucinations drop sharply when the generator is constrained to cite numbered spans such as [1] or [2] and an automated post-check validates every citation index against the retrieved pool. Measuring lexical grounding overlap and flagging out-of-range citation IDs ensures downstream users can audit every claim against the original document section or page number.

## Offline Evaluation Metrics
Evaluating a RAG pipeline requires separating retrieval quality from generation quality. Key retrieval metrics include Recall@K (whether the ground-truth document appears in the top K results), Mean Reciprocal Rank or MRR (which rewards placing the right document at rank 1 rather than rank 5), keyword coverage across retrieved chunks, and p50/p95 retrieval latency measured in milliseconds.
