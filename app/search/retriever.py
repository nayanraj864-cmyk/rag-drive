"""Finds the best chunks for a question: vector search and BM25, combined."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from app.embedding.base import Embedder
from app.search.versions import asks_for_other_version, current_doc_ids
from app.storage.database import ChunkRow, DocumentRow
from app.storage.store import Store

_RRF_K = 60  # standard constant for reciprocal rank fusion
_WORD = re.compile(r"\w+(?:-\w+)*")
_STOPWORDS = frozenset(
    "a an and are as at be by can could do does for from have how i if in is it its many me much my of on or "
    "our should that the their there they this to was we were what when where which who will with would you your".split()
)


@dataclass(frozen=True)
class Filters:
    file_name: str | None = None
    folder: str | None = None
    policy_code: str | None = None
    version: str | None = None

    def matches(self, document: DocumentRow) -> bool:
        folder = (self.folder or "").strip("/").casefold()
        path = f"{document.folder_path}/".casefold()
        return (
            _same(self.file_name, document.file_name)
            and _same(self.policy_code, document.policy_code)
            and _same(self.version, document.version)
            and (not folder or path.startswith(f"{folder}/"))
        )


def _same(wanted: str | None, actual: str | None) -> bool:
    return wanted is None or (actual or "").casefold() == wanted.casefold()


@dataclass(frozen=True)
class Result:
    chunk: ChunkRow
    document: DocumentRow
    is_current: bool


class Retriever:
    def __init__(
        self, store: Store, embedder: Embedder, today: Callable[[], date],
        candidates: int = 30, top_k: int = 8, archive_folders: tuple[str, ...] = ("archive",),
    ):
        self.store = store
        self.embedder = embedder
        self.today = today
        self.candidates = candidates
        self.top_k = top_k
        self.archive_folders = {name.casefold() for name in archive_folders}

    def search(self, query: str, levels: frozenset[str], filters: Filters) -> list[Result]:
        # 1. Access first: nothing after this line can see a document the role can't read.
        readable = [d for d in self.store.db.documents() if d.access_level in levels and not d.skip_reason]

        # 2. Then versions and filters.
        current = current_doc_ids(readable, self.today())
        any_version = asks_for_other_version(query) or filters.file_name or filters.version
        documents = {
            d.doc_id: d for d in readable if filters.matches(d) and (any_version or d.doc_id in current)
        }
        allowed = self._without_duplicates(documents, current)
        if not allowed:
            return []

        # 3. Both searches look only at the allowed chunks.
        by_vector = self.store.vectors.search(self.embedder.encode([query])[0], self.candidates, allowed)
        by_keyword = self.store.db.keyword_search(keyword_query(query), self.candidates, allowed)
        best = fuse(by_vector, by_keyword)[: self.top_k]
        return [
            Result(chunk, documents[chunk.doc_id], chunk.doc_id in current)
            for chunk in self.store.db.chunks(best)
            if chunk.doc_id in documents
        ]

    def _without_duplicates(self, documents: dict[str, DocumentRow], current: set[str]) -> list[int]:
        """Chunk IDs with one copy of each text, taken from the best document.
        The same text in two versions of a policy is not a duplicate."""

        def preference(doc_id: str) -> tuple:
            document = documents[doc_id]
            folders = {part.casefold() for part in document.folder_path.split("/")}
            looks_copied = bool(re.search(r"\bcopy\b|\(\d+\)", document.file_name, re.I))
            return doc_id not in current, bool(folders & self.archive_folders), looks_copied, document.path

        kept: dict[tuple, tuple[int, str]] = {}
        for chunk_id, doc_id, content_hash in self.store.db.chunk_hashes(list(documents)):
            document = documents[doc_id]
            key = (content_hash, document.policy_code, document.version)
            if key not in kept or preference(doc_id) < preference(kept[key][1]):
                kept[key] = (chunk_id, doc_id)
        return [chunk_id for chunk_id, _ in kept.values()]


def keyword_query(query: str) -> str:
    """An FTS5 query matching any word. Quoting makes a code such as SOP-SEC-014 an
    exact phrase, and stops users from injecting search operators."""
    words = dict.fromkeys(word.casefold() for word in _WORD.findall(query))
    useful = [word for word in words if word not in _STOPWORDS]
    return " OR ".join(f'"{word}"' for word in useful or words)


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: rewards chunks that rank high in either list, without
    having to compare cosine scores with BM25 scores."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (_RRF_K + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
