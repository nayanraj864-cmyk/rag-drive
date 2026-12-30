"""Splits a document into chunks, one heading section at a time."""

import hashlib
import re
from collections.abc import Callable

from app.processing.models import Block, Chunk

# A sentence ends at . ! or ?, but not after a list number such as "2."
_SENTENCE_END = re.compile(r"(?<!^\d\.)(?<!^\d\d\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_HEADING_TOKENS = 60  # longest heading kept in a chunk


class Chunker:
    def __init__(self, count_tokens: Callable[[str], int], max_tokens: int, words: int = 200, overlap: int = 30):
        self.count_tokens = count_tokens
        self.max_tokens = max_tokens
        self.words = words
        self.overlap = overlap

    def split(self, blocks: list[Block]) -> list[Chunk]:
        chunks = []
        title = heading = ""
        section: list[Block] = []
        for block in blocks:
            if block.kind in ("title", "heading"):
                chunks += self._split_section(title, heading, section)
                section = []
                if block.kind == "title":
                    title, heading = block.text, ""
                else:
                    heading = block.text
            else:
                section.append(block)
        chunks += self._split_section(title, heading, section)
        if not chunks and (title or heading):  # a document that is only headings
            chunks = self._split_section("", "", [b for b in blocks])
        return chunks

    def _split_section(self, title: str, heading: str, section: list[Block]) -> list[Chunk]:
        header = " > ".join(part for part in (title, heading) if part)
        header = self._fit(header, _HEADING_TOKENS)
        pieces = [piece for block in section for piece in self._pieces(header, block)]
        chunks: list[Chunk] = []
        current: list[Block] = []
        for piece in pieces:
            if current and not self._fits(header, [*current, piece]):
                chunks.append(self._build(header, current))
                current = self._overlap(current)
                if not self._fits(header, [*current, piece]):
                    current = []
            current.append(piece)
        if current:
            chunks.append(self._build(header, current))
        return chunks

    def _pieces(self, header: str, block: Block) -> list[Block]:
        """Sentences for text, whole rows for tables. Oversized pieces are cut."""
        texts = [block.text] if block.kind == "row" else _SENTENCE_END.split(block.text)
        pieces = []
        for text in texts:
            while text and not self._fits(header, [Block(block.kind, text, block.page)]):
                room = self.max_tokens - self.count_tokens(header) - 2
                head = self._fit(" ".join(text.split()[: self.words]), room)
                pieces.append(Block(block.kind, head, block.page))
                text = text[len(head):].strip()
            if text:
                pieces.append(Block(block.kind, text, block.page))
        return pieces

    def _fits(self, header: str, pieces: list[Block]) -> bool:
        text = self._join(pieces)
        return len(text.split()) <= self.words and self.count_tokens(f"{header}\n{text}") <= self.max_tokens

    def _fit(self, text: str, max_tokens: int) -> str:
        """The longest start of `text` that stays within `max_tokens`."""
        if self.count_tokens(text) <= max_tokens:
            return text
        low, high = 1, len(text)
        while low < high:
            middle = (low + high + 1) // 2
            if self.count_tokens(text[:middle]) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        cut = text[:low]
        return cut.rsplit(" ", 1)[0] if " " in cut and low < len(text) else cut

    def _overlap(self, pieces: list[Block]) -> list[Block]:
        """The last sentences of a chunk, repeated at the start of the next one.
        Table rows are complete on their own, so they are never repeated."""
        kept: list[Block] = []
        words = 0
        for piece in reversed(pieces):
            words += len(piece.text.split())
            if piece.kind == "row" or words > self.overlap:
                break
            kept.insert(0, piece)
        return kept

    @staticmethod
    def _join(pieces: list[Block]) -> str:
        return "\n".join(piece.text for piece in pieces)

    def _build(self, header: str, pieces: list[Block]) -> Chunk:
        text = self._join(pieces)
        return Chunk(text=text, heading=header, page=pieces[0].page, content_hash=content_hash(header, text))


def content_hash(*parts: str) -> str:
    """Equal for texts that differ only in spacing or letter case."""
    normalized = " ".join(" ".join(parts).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()
