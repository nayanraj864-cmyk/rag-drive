"""Keeps SQLite and the vector store in step.

SQLite is always written first and also holds a copy of every embedding. The vector
store is only a fast index over it, so any difference can be repaired from SQLite.
"""

import logging

import numpy as np

from app.processing.models import Chunk
from app.storage.database import Database, DocumentRow
from app.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Store:
    def __init__(self, database: Database, vectors: VectorStore):
        self.db = database
        self.vectors = vectors
        self.changes = 0  # goes up with every change that can affect an answer
        self.repair()

    def replace_document(
        self, document: DocumentRow, chunks: list[Chunk], embeddings: np.ndarray | None = None
    ) -> None:
        self.changes += 1
        removed, added = self.db.replace_document(document, chunks, embeddings)
        self.vectors.remove(removed)
        if added:
            self.vectors.add(added, embeddings)

    def update_location(self, doc_id: str, file_name: str, folder_path: str, access_level: str) -> None:
        self.changes += 1
        self.db.update_location(doc_id, file_name, folder_path, access_level)

    def delete_document(self, doc_id: str) -> None:
        self.changes += 1
        self.vectors.remove(self.db.delete_document(doc_id))

    def is_consistent(self) -> bool:
        return self.vectors.ids() == self.db.chunk_ids()

    def repair(self) -> bool:
        """Rebuild the vector store if it differs from SQLite. Returns True if it did."""
        if self.is_consistent():
            return False
        logger.warning("Vector index does not match SQLite. Rebuilding it.")
        ids, embeddings = self.db.embeddings()
        self.vectors.reset()
        if ids:
            self.vectors.add(ids, embeddings)
        self.vectors.save()
        return True
