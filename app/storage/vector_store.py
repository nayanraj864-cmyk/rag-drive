"""Vector storage. FAISS today; another engine only has to follow `VectorStore`."""

import os
import threading
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np


class VectorStore(Protocol):
    def add(self, ids: list[int], vectors: np.ndarray) -> None: ...

    def remove(self, ids: list[int]) -> None: ...

    def search(self, vector: np.ndarray, limit: int, allowed_ids: list[int]) -> list[int]:
        """IDs of the closest vectors, best first, looking only at `allowed_ids`."""

    def ids(self) -> set[int]: ...

    def reset(self) -> None: ...

    def save(self) -> None: ...


class FaissVectorStore:
    """Exact cosine search. `IndexIDMap2` lets us choose the IDs and delete by ID."""

    def __init__(self, path: Path, dimension: int):
        self.path = path
        self.dimension = dimension
        self._lock = threading.RLock()
        self._index = self._load()

    def _new_index(self) -> faiss.IndexIDMap2:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dimension))

    def _load(self) -> faiss.IndexIDMap2:
        if self.path.exists():
            try:
                index = faiss.read_index(str(self.path))
                if index.d == self.dimension:
                    return index
            except RuntimeError:
                pass  # damaged file: start empty, SQLite refills it (see Store.repair)
        return self._new_index()

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if ids:
            with self._lock:
                self._index.add_with_ids(vectors, np.array(ids, dtype="int64"))

    def remove(self, ids: list[int]) -> None:
        if ids:
            with self._lock:
                self._index.remove_ids(np.array(ids, dtype="int64"))

    def search(self, vector: np.ndarray, limit: int, allowed_ids: list[int]) -> list[int]:
        if not allowed_ids:
            return []
        selector = faiss.IDSelectorBatch(np.array(allowed_ids, dtype="int64"))
        with self._lock:
            _, ids = self._index.search(
                vector.reshape(1, -1), limit, params=faiss.SearchParameters(sel=selector)
            )
        return [int(i) for i in ids[0] if i != -1]

    def ids(self) -> set[int]:
        with self._lock:
            return set(faiss.vector_to_array(self._index.id_map).tolist())

    def reset(self) -> None:
        with self._lock:
            self._index = self._new_index()

    def save(self) -> None:
        """Write to a temporary file first, so a crash can't leave half an index."""
        temporary = self.path.with_suffix(".tmp")
        with self._lock:
            faiss.write_index(self._index, str(temporary))
        os.replace(temporary, self.path)
