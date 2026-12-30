"""Small data classes passed between the processing steps."""

from dataclasses import dataclass
from datetime import date
from typing import Literal


class SkipFile(Exception):
    """The file can't be indexed (empty, corrupt, unsupported). The message says why."""


@dataclass(frozen=True)
class Block:
    """One heading, paragraph or table row, in reading order."""

    kind: Literal["title", "heading", "text", "row"]
    text: str
    page: int = 1


@dataclass(frozen=True)
class Chunk:
    text: str
    heading: str  # e.g. "Leave Policy > Entitlement"
    page: int
    content_hash: str

    @property
    def search_text(self) -> str:
        """What gets embedded and keyword-indexed: the text plus its headings."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


@dataclass(frozen=True)
class PolicyInfo:
    code: str | None = None
    version: str | None = None
    effective_date: date | None = None
