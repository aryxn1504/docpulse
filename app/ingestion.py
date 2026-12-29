"""Document parsing and heading-aware sliding-window chunking."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from .config import CHUNK_OVERLAP, CHUNK_SIZE

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".py", ".ts", ".js", ".json", ".yaml", ".yml"}
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    section: str
    page: int | None
    chunk_index: int
    text: str
    word_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def make_doc_id(filename: str, content: str) -> str:
    digest = hashlib.sha1(f"{filename}:{content[:2000]}".encode("utf-8", errors="ignore")).hexdigest()
    return f"doc_{digest[:12]}"


def extract_text_from_bytes(filename: str, raw: bytes) -> list[tuple[int | None, str]]:
    """Return list of (page_number_or_None, text) segments from file bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support requires pypdf to be installed.") from exc
        reader = PdfReader(io.BytesIO(raw))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        return pages

    decoded = raw.decode("utf-8", errors="ignore").replace("\r\n", "\n").strip()
    return [(None, decoded)] if decoded else []


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown/text into (section_heading, section_body) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    buf: list[str] = []

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            if buf and "\n".join(buf).strip():
                sections.append((current_heading, buf))
            current_heading = m.group(2).strip()
            buf = []
        else:
            buf.append(line)

    if buf and "\n".join(buf).strip():
        sections.append((current_heading, buf))

    return [(h, "\n".join(lines_).strip()) for h, lines_ in sections]


def sliding_window_words(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Chunk text by word window with overlap so context spans chunk boundaries."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_document(
    filename: str,
    raw: bytes,
    doc_id: str | None = None,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> tuple[str, list[Chunk]]:
    """Parse raw file bytes into structured Chunk objects."""
    segments = extract_text_from_bytes(filename, raw)
    full_text = "\n\n".join(seg for _, seg in segments)
    if not full_text.strip():
        raise ValueError(f"No readable text extracted from '{filename}'.")

    resolved_doc_id = doc_id or make_doc_id(filename, full_text)
    chunks: list[Chunk] = []
    idx = 0

    for page_num, seg_text in segments:
        sections = split_into_sections(seg_text)
        for section, body in sections:
            for piece in sliding_window_words(body, chunk_size=chunk_size, overlap=overlap):
                cid = f"{resolved_doc_id}_c{idx:03d}"
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        doc_id=resolved_doc_id,
                        filename=filename,
                        section=section,
                        page=page_num,
                        chunk_index=idx,
                        text=piece,
                        word_count=len(piece.split()),
                    )
                )
                idx += 1

    return resolved_doc_id, chunks
