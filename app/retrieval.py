"""Hybrid retrieval engine: BM25Okapi + Dense Vector + RRF Fusion + Reranker."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import CROSS_ENCODER_MODEL, EMBEDDER_MODE, RRF_K, SBERT_MODEL
from .ingestion import Chunk

RetrievalMode = Literal["dense", "bm25", "hybrid_rrf", "hybrid_rerank"]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "does", "do", "can", "into", "between",
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]+")


def tokenize(text: str, remove_stop: bool = True) -> list[str]:
    tokens = [t.lower().strip(".-") for t in TOKEN_RE.findall(text)]
    tokens = [t for t in tokens if len(t) > 1]
    if remove_stop:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_dict(),
            "score": round(float(self.score), 4),
            "bm25_score": round(float(self.bm25_score), 4),
            "dense_score": round(float(self.dense_score), 4),
            "rrf_score": round(float(self.rrf_score), 4),
            "rerank_score": round(float(self.rerank_score), 4),
        }


class BM25Index:
    """Exact BM25Okapi sparse lexical retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.n_docs: int = 0

    def fit(self, corpus: list[str]) -> None:
        self.n_docs = len(corpus)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for doc in corpus:
            toks = tokenize(doc)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        if self.n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        q_toks = tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_toks or self.avgdl == 0:
            return scores

        for i in range(self.n_docs):
            tf = self.doc_freqs[i]
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
            s = 0.0
            for t in q_toks:
                freq = tf.get(t, 0)
                if freq == 0:
                    continue
                s += self.idf.get(t, 0.0) * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[i] = s
        return scores


class DenseIndex:
    """Dense semantic vector index.

    Uses sentence-transformers when DOCPULSE_EMBEDDER=sbert, otherwise uses a fast
    offline TF-IDF + SVD latent-semantic vector index (clearly labeled).
    """

    def __init__(self, mode: str = EMBEDDER_MODE) -> None:
        self.requested_mode = mode
        self.backend_name = "tfidf-lsa-offline"
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._sbert = None
        self.vectors: np.ndarray | None = None

    def _ensure_sbert(self):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer

            self._sbert = SentenceTransformer(SBERT_MODEL)
            self.backend_name = SBERT_MODEL
        return self._sbert

    def fit(self, corpus: list[str]) -> None:
        if not corpus:
            self.vectors = np.zeros((0, 1), dtype=np.float32)
            return

        if self.requested_mode == "sbert":
            try:
                model = self._ensure_sbert()
                vecs = model.encode(corpus, normalize_embeddings=True, show_progress_bar=False)
                self.vectors = np.asarray(vecs, dtype=np.float32)
                return
            except Exception:
                self.backend_name = "tfidf-lsa-fallback"

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=12000)
        tfidf = self._vectorizer.fit_transform(corpus)
        n_docs, n_feats = tfidf.shape
        n_comp = min(64, n_docs - 1, n_feats - 1)
        if n_comp >= 4:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            reduced = self._svd.fit_transform(tfidf)
            self.vectors = normalize(reduced).astype(np.float32)
            self.backend_name = "tfidf-svd-offline"
        else:
            self._svd = None
            self.vectors = normalize(tfidf).toarray().astype(np.float32)
            self.backend_name = "tfidf-cosine-offline"

    def score_all(self, query: str) -> np.ndarray:
        if self.vectors is None or self.vectors.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)

        if self._sbert is not None and self.backend_name == SBERT_MODEL:
            qv = np.asarray(
                self._sbert.encode([query], normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )[0]
            return self.vectors @ qv

        assert self._vectorizer is not None
        q_tfidf = self._vectorizer.transform([query])
        if self._svd is not None:
            qv = normalize(self._svd.transform(q_tfidf)).astype(np.float32)[0]
        else:
            qv = normalize(q_tfidf).toarray().astype(np.float32)[0]
        return self.vectors @ qv


def reciprocal_rank_fusion(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    k: int = RRF_K,
    bm25_weight: float = 0.55,
    dense_weight: float = 0.45,
) -> np.ndarray:
    n = len(bm25_scores)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    bm25_order = np.argsort(-bm25_scores, kind="stable")
    dense_order = np.argsort(-dense_scores, kind="stable")

    fused = np.zeros(n, dtype=np.float32)
    for rank, idx in enumerate(bm25_order, start=1):
        if bm25_scores[idx] > 0:
            fused[idx] += bm25_weight / (k + rank)
    for rank, idx in enumerate(dense_order, start=1):
        fused[idx] += dense_weight / (k + rank)
    return fused


class Reranker:
    """Multi-signal reranker combining lexical coverage, phrase overlap, heading match,
    and query-term proximity. Optionally upgrades to a CrossEncoder when sbert mode is active.
    """

    def __init__(self, use_cross_encoder: bool = False) -> None:
        self.use_cross_encoder = use_cross_encoder
        self._ce = None

    def score_pair(self, query: str, chunk: Chunk, bm25_norm: float, dense_norm: float) -> float:
        q_lower = query.lower().strip()
        q_toks = tokenize(query)
        text_lower = chunk.text.lower()
        heading_lower = chunk.section.lower()
        c_toks = set(tokenize(chunk.text))
        h_toks = set(tokenize(chunk.section))

        if not q_toks:
            return 0.5 * bm25_norm + 0.5 * dense_norm

        coverage = len(set(q_toks) & c_toks) / len(set(q_toks))
        heading_overlap = len(set(q_toks) & h_toks) / len(set(q_toks))

        # Bigram / exact phrase bonus
        phrase_bonus = 0.0
        if len(q_toks) >= 2:
            bigrams = [f"{q_toks[i]} {q_toks[i+1]}" for i in range(len(q_toks) - 1)]
            hits = sum(1 for bg in bigrams if bg in text_lower or bg in heading_lower)
            phrase_bonus = hits / len(bigrams)
        elif q_lower and q_lower in text_lower:
            phrase_bonus = 1.0

        # Query-term proximity bonus (shorter span containing matched terms = tighter match)
        positions = []
        raw_words = tokenize(chunk.text, remove_stop=False)
        q_set = set(q_toks)
        for pos, w in enumerate(raw_words):
            if w in q_set:
                positions.append((pos, w))
        proximity = 0.0
        if len({w for _, w in positions}) >= 2:
            span = positions[-1][0] - positions[0][0] + 1
            distinct = len({w for _, w in positions})
            proximity = min(1.0, (distinct * 2.5) / max(span, 1))

        return (
            0.34 * coverage
            + 0.16 * heading_overlap
            + 0.18 * phrase_bonus
            + 0.10 * proximity
            + 0.14 * bm25_norm
            + 0.08 * dense_norm
        )

    def rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []

        if self.use_cross_encoder:
            try:
                if self._ce is None:
                    from sentence_transformers import CrossEncoder

                    self._ce = CrossEncoder(CROSS_ENCODER_MODEL)
                pairs = [[query, c.chunk.text] for c in candidates]
                ce_scores = self._ce.predict(pairs)
                for cand, s in zip(candidates, ce_scores):
                    cand.rerank_score = float(s)
                    cand.score = float(s)
                return sorted(candidates, key=lambda c: c.score, reverse=True)
            except Exception:
                pass

        max_b = max((c.bm25_score for c in candidates), default=0.0) or 1.0
        max_d = max((max(0.0, c.dense_score) for c in candidates), default=0.0) or 1.0

        for cand in candidates:
            b_norm = max(0.0, cand.bm25_score) / max_b
            d_norm = max(0.0, cand.dense_score) / max_d
            r_score = self.score_pair(query, cand.chunk, b_norm, d_norm)
            cand.rerank_score = r_score
            cand.score = r_score

        return sorted(candidates, key=lambda c: c.score, reverse=True)


class HybridRetriever:
    """Unified index supporting dense, bm25, hybrid_rrf, and hybrid_rerank modes."""

    def __init__(self, embedder_mode: str = EMBEDDER_MODE) -> None:
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index()
        self.dense = DenseIndex(mode=embedder_mode)
        self.reranker = Reranker(use_cross_encoder=(embedder_mode == "sbert"))

    @property
    def embedder_name(self) -> str:
        return self.dense.backend_name

    def rebuild(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        corpus = [f"{c.section}\n{c.text}" for c in self.chunks]
        self.bm25.fit(corpus)
        self.dense.fit(corpus)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
    ) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        if not self.chunks:
            return [], 0.0

        bm25_s = self.bm25.score_all(query)
        dense_s = self.dense.score_all(query)
        rrf_s = reciprocal_rank_fusion(bm25_s, dense_s)

        if mode == "bm25":
            order = np.argsort(-bm25_s, kind="stable")[:top_k]
            results = [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(bm25_s[i]),
                    bm25_score=float(bm25_s[i]),
                    dense_score=float(dense_s[i]),
                    rrf_score=float(rrf_s[i]),
                )
                for i in order
            ]
        elif mode == "dense":
            order = np.argsort(-dense_s, kind="stable")[:top_k]
            results = [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(dense_s[i]),
                    bm25_score=float(bm25_s[i]),
                    dense_score=float(dense_s[i]),
                    rrf_score=float(rrf_s[i]),
                )
                for i in order
            ]
        elif mode == "hybrid_rrf":
            order = np.argsort(-rrf_s, kind="stable")[:top_k]
            results = [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(rrf_s[i]),
                    bm25_score=float(bm25_s[i]),
                    dense_score=float(dense_s[i]),
                    rrf_score=float(rrf_s[i]),
                )
                for i in order
            ]
        else:  # hybrid_rerank
            pool_size = min(len(self.chunks), max(top_k * 3, 12))
            order = np.argsort(-rrf_s, kind="stable")[:pool_size]
            candidates = [
                RetrievedChunk(
                    chunk=self.chunks[i],
                    score=float(rrf_s[i]),
                    bm25_score=float(bm25_s[i]),
                    dense_score=float(dense_s[i]),
                    rrf_score=float(rrf_s[i]),
                )
                for i in order
            ]
            results = self.reranker.rerank(query, candidates)[:top_k]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms
