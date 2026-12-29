"""Citation-grounded answer synthesizer with optional Groq / Gemini LLM backends."""

from __future__ import annotations

import re
from typing import Any

from .config import GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL
from .retrieval import RetrievedChunk, tokenize

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CITATION_RE = re.compile(r"\[(\d+)\]")


def _build_context_block(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for i, item in enumerate(retrieved, start=1):
        loc = f"p.{item.chunk.page}" if item.chunk.page else item.chunk.section
        blocks.append(f"[{i}] ({item.chunk.filename} — {loc})\n{item.chunk.text}")
    return "\n\n".join(blocks)


def _extractive_cited_answer(question: str, retrieved: list[RetrievedChunk], max_sentences: int = 3) -> str:
    """Deterministic zero-key synthesizer that picks top query-relevant sentences with inline [N] citations."""
    if not retrieved:
        return "No relevant documents are indexed yet. Upload documents or load the sample corpus first."

    q_toks = set(tokenize(question))
    scored: list[tuple[float, int, str]] = []

    for idx, item in enumerate(retrieved, start=1):
        rank_bonus = 1.0 / (idx + 0.5)
        for sent in SENT_SPLIT_RE.split(item.chunk.text):
            s = re.sub(r"^#{1,4}\s*", "", sent).strip()
            if len(s) < 25:
                continue
            s_toks = set(tokenize(s))
            overlap = len(q_toks & s_toks) / max(len(q_toks), 1)
            if overlap == 0 and idx > 1:
                continue
            score = overlap * 2.0 + rank_bonus * 0.45
            scored.append((score, idx, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    seen: set[str] = set()
    for _, cite_idx, sent in scored:
        key = sent.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        clean = sent.rstrip(".")
        picked.append(f"{clean} [{cite_idx}].")
        if len(picked) >= max_sentences:
            break

    if not picked:
        fallback = retrieved[0].chunk.text.strip()[:260].rstrip(".")
        return f"{fallback} [1]."
    return " ".join(picked)


def _call_groq(question: str, context: str) -> str | None:
    if not GROQ_API_KEY:
        return None
    try:
        import httpx

        prompt = (
            "Answer the question strictly using the numbered context snippets below. "
            "Cite sources inline using [1], [2], etc. If the context does not contain the answer, "
            "say so explicitly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 350,
            },
            timeout=18.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def _call_gemini(question: str, context: str) -> str | None:
    if not GEMINI_API_KEY:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "Answer the question strictly using the numbered context snippets below. "
            "Cite sources inline using [1], [2], etc. If the context does not contain the answer, "
            "say so explicitly.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        res = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return (res.text or "").strip() or None
    except Exception:
        return None


def compute_grounding_metrics(answer: str, retrieved: list[RetrievedChunk]) -> dict[str, Any]:
    """Measure citation validity and lexical grounding against cited chunks."""
    raw_cites = [int(m) for m in CITATION_RE.findall(answer)]
    valid_cites = sorted({c for c in raw_cites if 1 <= c <= len(retrieved)})
    invalid_cites = sorted({c for c in raw_cites if c < 1 or c > len(retrieved)})

    source_text = " ".join(retrieved[c - 1].chunk.text for c in valid_cites) if valid_cites else ""
    source_toks = set(tokenize(source_text))
    ans_toks = set(tokenize(answer))
    grounding_overlap = (len(ans_toks & source_toks) / len(ans_toks)) if ans_toks else 0.0

    return {
        "citations_used": valid_cites,
        "invalid_citations": invalid_cites,
        "citation_count": len(valid_cites),
        "grounding_overlap": round(grounding_overlap, 4),
    }


def synthesize_answer(question: str, retrieved: list[RetrievedChunk]) -> dict[str, Any]:
    """Generate a citation-grounded answer and return answer + generator metadata + grounding metrics."""
    context = _build_context_block(retrieved)
    answer = None
    generator = "extractive-cited"

    if retrieved:
        answer = _call_groq(question, context)
        if answer:
            generator = f"groq:{GROQ_MODEL}"
        else:
            answer = _call_gemini(question, context)
            if answer:
                generator = f"gemini:{GEMINI_MODEL}"

    if not answer:
        answer = _extractive_cited_answer(question, retrieved)

    metrics = compute_grounding_metrics(answer, retrieved)
    return {
        "answer": answer,
        "generator": generator,
        **metrics,
    }
