"""SQLite persistence layer for indexed documents, chunks, and eval runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH
from .ingestion import Chunk


class DocStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    total_words INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    section TEXT NOT NULL,
                    page INTEGER,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    word_count INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    embedder TEXT NOT NULL,
                    dataset_size INTEGER NOT NULL,
                    results_json TEXT NOT NULL
                );
                """
            )

    def upsert_document(self, doc_id: str, filename: str, chunks: list[Chunk]) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        total_words = sum(c.word_count for c in chunks)
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "INSERT INTO documents (doc_id, filename, chunk_count, total_words, created_at) VALUES (?, ?, ?, ?, ?)",
                (doc_id, filename, len(chunks), total_words, now),
            )
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, doc_id, filename, section, page, chunk_index, text, word_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (c.chunk_id, c.doc_id, c.filename, c.section, c.page, c.chunk_index, c.text, c.word_count)
                    for c in chunks
                ],
            )
        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "total_words": total_words,
            "created_at": now,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, filename, chunk_count, total_words, created_at FROM documents ORDER BY filename ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def load_all_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, doc_id, filename, section, page, chunk_index, text, word_count FROM chunks ORDER BY filename, chunk_index"
            ).fetchall()
        return [
            Chunk(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                filename=r["filename"],
                section=r["section"],
                page=r["page"],
                chunk_index=r["chunk_index"],
                text=r["text"],
                word_count=r["word_count"],
            )
            for r in rows
        ]

    def save_eval_run(self, embedder: str, dataset_size: int, results: dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO eval_runs (created_at, embedder, dataset_size, results_json) VALUES (?, ?, ?, ?)",
                (now, embedder, dataset_size, json.dumps(results)),
            )
            return int(cur.lastrowid)

    def get_latest_eval_run(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT run_id, created_at, embedder, dataset_size, results_json FROM eval_runs ORDER BY run_id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return {
            "run_id": row["run_id"],
            "created_at": row["created_at"],
            "embedder": row["embedder"],
            "dataset_size": row["dataset_size"],
            "results": json.loads(row["results_json"]),
        }
