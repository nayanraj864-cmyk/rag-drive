import json

import pytest

from app.llm.base import LLMError
from app.search.answer import NOT_FOUND, AnswerCache, Answer
from tests.conftest import KEYS

EMPLOYEE = {"X-API-Key": KEYS["employee"]}


@pytest.fixture
def office(small):
    (small.folder / "a.txt").write_text("The office opens at nine.")
    small.sync()
    return small


def test_response_shape(office):
    assert office.ask("When does the office open?", "opens") == {
        "answer": "The office opens at nine.", "sources": ["a.txt"]
    }


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "   "}, {"query": "?!"}, {"query": "x" * 1001}])
def test_bad_questions_are_rejected(small, body):
    assert small.client.post("/ask", json=body, headers=EMPLOYEE).status_code == 422


def test_empty_index_does_not_call_the_model(small):
    assert small.ask("Anything?") == {"answer": NOT_FOUND, "sources": []}
    assert small.llm.calls == 0


@pytest.mark.parametrize("citations", [[], [{"document_id": 1, "quote": "opens at noon"}]])
def test_answers_without_a_real_quote_are_rejected(office, monkeypatch, citations):
    reply = json.dumps({"answer_found": True, "answer": "It opens at noon.", "citations": citations})
    monkeypatch.setattr(office.llm, "generate_json", lambda *_: reply)
    assert office.ask("When does the office open?") == {"answer": NOT_FOUND, "sources": []}


def test_model_problems_give_503_and_are_not_cached(office, monkeypatch):
    def fail(*_):
        raise LLMError("Gemini is not set up")

    for broken in (fail, lambda *_: "not json"):
        monkeypatch.setattr(office.llm, "generate_json", broken)
        response = office.client.post("/ask", json={"query": "When does it open?"}, headers=EMPLOYEE)
        assert response.status_code == 503
    monkeypatch.undo()
    assert office.ask("When does it open?", "opens")["sources"] == ["a.txt"]


def test_cache_is_used_and_cleared_only_by_changes(office):
    ask = lambda: office.ask("When does the office open?", "opens")
    ask(), ask()
    assert office.llm.calls == 1
    office.sync()  # nothing changed
    ask()
    assert office.llm.calls == 1
    (office.folder / "empty.txt").write_text("")
    office.sync()
    ask()
    assert office.llm.calls == 2
    office.sync()  # the same empty file again is not a change
    ask()
    assert office.llm.calls == 2


def test_answer_written_during_a_change_is_not_cached():
    cache = AnswerCache(10)
    generation = cache.generation()
    cache.clear()
    cache.put(("q",), Answer(answer="old", sources=[]), generation)
    assert cache.get(("q",)) is None


def test_health(office):
    assert office.client.get("/health").json() == {"status": "ok"}
    office.services.store.vectors.reset()
    assert office.client.get("/health").status_code == 503
