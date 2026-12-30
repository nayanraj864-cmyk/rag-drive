"""SQLite: the main record of documents, chunks, metadata and embeddings."""

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from app.processing.models import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS documents (
    doc_id         TEXT PRIMARY KEY,
    source         TEXT NOT NULL,
    file_name      TEXT NOT NULL,
    folder_path    TEXT NOT NULL,
    access_level   TEXT NOT NULL,
    change_token   TEXT NOT NULL,
    content_hash   TEXT NOT NULL,
    policy_code    TEXT,
    version        TEXT,
    effective_date TEXT,
    skip_reason    TEXT              -- NULL when the document is indexed
);

-- AUTOINCREMENT never reuses an ID, so an ID always means the same chunk.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    heading      TEXT NOT NULL,
    text         TEXT NOT NULL,
    page         INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    embedding    BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(doc_id);

-- Every chunk with its full metadata. File details live once, in `documents`,
-- so a rename or an access change reaches all chunks at the same moment.
CREATE VIEW IF NOT EXISTS chunk_details AS
    SELECT c.chunk_id, c.heading, c.text, c.page, c.content_hash, d.doc_id, d.source,
           d.file_name, d.folder_path, d.access_level, d.policy_code, d.version, d.effective_date
    FROM chunks c JOIN documents d USING (doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(search_text, tokenize = 'porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunk_added AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, search_text) VALUES (new.chunk_id, new.heading || char(10) || new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunk_removed AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = old.chunk_id;
END;
"""


@dataclass(frozen=True)
class DocumentRow:
    doc_id: str
    source: str
    file_name: str
    folder_path: str
    access_level: str
    change_token: str
    content_hash: str = ""
    policy_code: str | None = None
    version: str | None = None
    effective_date: date | None = None
    skip_reason: str | None = None

    @property
    def path(self) -> str:
        return f"{self.folder_path}/{self.file_name}" if self.folder_path else self.file_name


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: int
    doc_id: str
    heading: str
    text: str
    page: int
    content_hash: str


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")  # /ask can read while a sync writes
            db.executescript(_SCHEMA)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('database_id', ?)", (uuid.uuid4().hex[:8],))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A short-lived connection: commits on success, rolls back on error."""
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ---------- small key/value notes ----------

    def get_meta(self, key: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    # ---------- writing ----------

    def replace_document(
        self, document: DocumentRow, chunks: list[Chunk], embeddings: np.ndarray | None
    ) -> tuple[list[int], list[int]]:
        """Swap in a document's new chunks as one transaction, so a crash leaves
        either the old version or the new one. Returns (removed IDs, added IDs)."""
        with self._connect() as db:
            removed = self._chunk_ids(db, document.doc_id)
            db.execute("DELETE FROM documents WHERE doc_id = ?", (document.doc_id,))
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document.doc_id, document.source, document.file_name, document.folder_path,
                    document.access_level, document.change_token, document.content_hash,
                    document.policy_code, document.version,
                    document.effective_date.isoformat() if document.effective_date else None,
                    document.skip_reason,
                ),
            )
            added = [
                db.execute(
                    "INSERT INTO chunks (doc_id, heading, text, page, content_hash, embedding) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (document.doc_id, c.heading, c.text, c.page, c.content_hash, embeddings[i].tobytes()),
                ).lastrowid
                for i, c in enumerate(chunks)
            ]
        return removed, added

    def update_location(self, doc_id: str, file_name: str, folder_path: str, access_level: str) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE documents SET file_name = ?, folder_path = ?, access_level = ? WHERE doc_id = ?",
                (file_name, folder_path, access_level, doc_id),
            )

    def update_change_token(self, doc_id: str, change_token: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE documents SET change_token = ? WHERE doc_id = ?", (change_token, doc_id))

    def delete_document(self, doc_id: str) -> list[int]:
        with self._connect() as db:
            removed = self._chunk_ids(db, doc_id)
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return removed

    @staticmethod
    def _chunk_ids(db: sqlite3.Connection, doc_id: str) -> list[int]:
        return [row[0] for row in db.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,))]

    # ---------- reading ----------

    def documents(self) -> list[DocumentRow]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM documents ORDER BY folder_path, file_name").fetchall()
        return [
            DocumentRow(**{
                **dict(row),
                "effective_date": date.fromisoformat(row["effective_date"]) if row["effective_date"] else None,
            })
            for row in rows
        ]

    def chunk_ids(self) -> set[int]:
        with self._connect() as db:
            return {row[0] for row in db.execute("SELECT chunk_id FROM chunks")}

    def chunk_hashes(self, doc_ids: list[str]) -> list[tuple[int, str, str]]:
        """(chunk ID, document ID, content hash) for every chunk of these documents."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT chunk_id, doc_id, content_hash FROM chunks "
                "WHERE doc_id IN (SELECT value FROM json_each(?)) ORDER BY chunk_id",
                (json.dumps(doc_ids),),
            )
            return [tuple(row) for row in rows]

    def chunks(self, chunk_ids: list[int]) -> list[ChunkRow]:
        """Chunks in the order of the given IDs. IDs that no longer exist are left out."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT chunk_id, doc_id, heading, text, page, content_hash FROM chunks "
                "WHERE chunk_id IN (SELECT value FROM json_each(?))",
                (json.dumps(chunk_ids),),
            ).fetchall()
        found = {row["chunk_id"]: ChunkRow(**dict(row)) for row in rows}
        return [found[i] for i in chunk_ids if i in found]

    def embeddings(self) -> tuple[list[int], np.ndarray | None]:
        with self._connect() as db:
            rows = db.execute("SELECT chunk_id, embedding FROM chunks ORDER BY chunk_id").fetchall()
        if not rows:
            return [], None
        return [r[0] for r in rows], np.stack([np.frombuffer(r[1], dtype="float32") for r in rows])

    def keyword_search(self, match: str, limit: int, allowed_ids: list[int]) -> list[int]:
        """BM25 search, best first, looking only at `allowed_ids`."""
        if not match or not allowed_ids:
            return []
        with self._connect() as db:
            rows = db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "AND rowid IN (SELECT value FROM json_each(?)) ORDER BY bm25(chunks_fts), rowid LIMIT ?",
                (match, json.dumps(allowed_ids), limit),
            )
            return [row[0] for row in rows]
