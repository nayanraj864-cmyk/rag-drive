"""Answers a question: search, ask the LLM, then check its citations."""

import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from datetime import date

from pydantic import BaseModel, ValidationError

from app.llm.base import LLM, LLMError
from app.search.prompt import ANSWER_SCHEMA, SYSTEM_PROMPT, build_user_message, remove_instructions
from app.search.retriever import Filters, Result, Retriever

logger = logging.getLogger(__name__)

NOT_FOUND = "I could not find the answer to this in the available documents."


class Answer(BaseModel):
    answer: str
    sources: list[str]


class _Citation(BaseModel):
    document_id: int
    quote: str


class _Reply(BaseModel):
    answer_found: bool
    answer: str
    citations: list[_Citation]


class AnswerCache:
    """Remembers recent answers. Keys include the caller's access levels."""

    def __init__(self, size: int):
        self._size = size
        self._answers: OrderedDict[tuple, Answer] = OrderedDict()
        self._generation = 0
        self._lock = threading.Lock()

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def get(self, key: tuple) -> Answer | None:
        with self._lock:
            if key in self._answers:
                self._answers.move_to_end(key)
            return self._answers.get(key)

    def put(self, key: tuple, answer: Answer, generation: int) -> None:
        """Skipped if the cache was cleared while this answer was being written,
        because the answer may be based on documents that have since changed."""
        with self._lock:
            if generation != self._generation or self._size < 1:
                return
            self._answers[key] = answer
            if len(self._answers) > self._size:
                self._answers.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._answers.clear()
            self._generation += 1


class AnswerService:
    def __init__(self, retriever: Retriever, llm: LLM, cache: AnswerCache, today: Callable[[], date]):
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.today = today

    def ask(self, query: str, levels: frozenset[str], filters: Filters = Filters()) -> Answer:
        # The date is part of the key because a new policy version can take effect overnight.
        key = (levels, " ".join(query.casefold().split()), filters, self.today())
        if cached := self.cache.get(key):
            return cached
        generation = self.cache.generation()
        answer = self._answer(query, levels, filters)
        self.cache.put(key, answer, generation)
        return answer

    def _answer(self, query: str, levels: frozenset[str], filters: Filters) -> Answer:
        results = self.retriever.search(query, levels, filters)
        if not results:
            return Answer(answer=NOT_FOUND, sources=[])
        reply_text = self.llm.generate_json(
            SYSTEM_PROMPT, build_user_message(query, results, self.today()), ANSWER_SCHEMA
        )
        try:
            reply = _Reply.model_validate_json(reply_text)
        except ValidationError as error:
            raise LLMError("The language model returned an unreadable reply") from error

        sources = supported_sources(reply.citations, results)
        if not reply.answer_found or not reply.answer.strip() or not sources:
            if reply.answer_found:
                logger.warning("Rejected an answer because none of its quotes were in the documents")
            return Answer(answer=NOT_FOUND, sources=[])
        return Answer(answer=reply.answer.strip(), sources=sources)


def supported_sources(citations: list[_Citation], results: list[Result]) -> list[str]:
    """File names of the citations whose quote really appears in the cited chunk."""
    sources = []
    for citation in citations:
        if not 1 <= citation.document_id <= len(results):
            continue
        result = results[citation.document_id - 1]
        text = f"{result.chunk.heading}\n{remove_instructions(result.chunk.text)}"
        if _contains(text, citation.quote) and result.document.file_name not in sources:
            sources.append(result.document.file_name)
    return sources


def _contains(text: str, quote: str) -> bool:
    """Compares words only, so differences in spacing or punctuation don't matter.
    A quote shortened with "..." is checked part by part."""
    words = _words(text)
    parts = [_words(part) for part in re.split(r"\.{3}|…", quote)]
    parts = [part for part in parts if part.strip()]
    return bool(parts) and all(part in words for part in parts)


def _words(text: str) -> str:
    words = re.findall(r"[^\W_]+", text.casefold())
    return f" {' '.join(words)} "
