"""Checks the Gemini adapter: the real SDK talks to a small fake server."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.llm.base import LLMError
from app.llm.gemini import GeminiLLM
from app.search.prompt import ANSWER_SCHEMA

KEY = "test-gemini-key-1234567890"


def reply(status="completed", text='{"ok": true}'):
    steps = [{"type": "model_output", "content": [{"type": "text", "text": text}]}] if text else []
    return 200, {
        "id": "x", "object": "interaction", "model": "gemini-3.8-flash", "status": status, "steps": steps,
        "created": "2026-01-01T00:00:00Z", "updated": "2026-01-01T00:00:00Z",
    }


def error(status, message="details"):
    return status, {"error": {"code": status, "message": message}}


@pytest.fixture
def server(monkeypatch):
    """A fake Gemini that gives `replies` in order. The last one repeats."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            fake.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            status, body = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
            time.sleep(fake.delay)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    monkeypatch.setattr("app.llm.gemini._ATTEMPTS", 2)
    fake = HTTPServer(("127.0.0.1", 0), Handler)
    fake.replies, fake.requests, fake.delay = [reply()], [], 0
    threading.Thread(target=fake.serve_forever, args=(0.05,), daemon=True).start()
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.fixture
def gemini(server):
    return GeminiLLM("gemini-3.8-flash", "medium", KEY, f"http://127.0.0.1:{server.server_port}")


def test_request_and_reply(gemini, server):
    assert gemini.generate_json("rules", "question", ANSWER_SCHEMA) == '{"ok": true}'
    request = server.requests[0]
    assert (request["model"], request["system_instruction"], request["input"]) == ("gemini-3.8-flash", "rules", "question")
    assert request["response_format"]["schema"] == ANSWER_SCHEMA
    assert request["generation_config"] == {"thinking_level": "medium"}
    assert request["store"] is False


def test_a_busy_server_is_tried_again(gemini, server):
    server.replies = [error(503), reply()]
    assert gemini.generate_json("s", "u", {}) == '{"ok": true}'
    assert len(server.requests) == 2


@pytest.mark.parametrize("bad, message", [
    (reply("incomplete", '{"ok"'), "incomplete"), (reply("failed", ""), "failed"), (reply(text=""), "no complete answer"),
    (error(400, "API key not valid. Please pass a valid API key."), "rejected the API key"), (error(400), "HTTP 400"),
    (error(403), "rejected the API key"), (error(404), "LLM_MODEL"), (error(429), "usage limit"), (error(500), "HTTP 500"), (error(503), "overloaded"),
])
def test_problems_become_clear_errors(gemini, server, caplog, bad, message):
    server.replies = [bad]
    with pytest.raises(LLMError, match=message) as caught:
        gemini.generate_json("s", "u", {})
    assert KEY not in str(caught.value) + caplog.text


def test_slow_server_is_not_blamed_on_the_connection(server, monkeypatch):
    monkeypatch.setattr("app.llm.gemini._TIMEOUT_MS", 200)
    monkeypatch.setattr("app.llm.gemini._ATTEMPTS", 1)
    server.delay = 0.6
    with pytest.raises(LLMError, match="too slow"):
        GeminiLLM("gemini-3.8-flash", "low", KEY, f"http://127.0.0.1:{server.server_port}").generate_json("s", "u", {})


def test_unreachable_server():
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as closed:
        url = f"http://127.0.0.1:{closed.server_port}"
    with pytest.raises(LLMError, match="internet connection"):
        GeminiLLM("gemini-3.8-flash", "low", KEY, url).generate_json("s", "u", {})


def test_missing_key_is_reported_only_when_asking():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM("gemini-3.8-flash", "medium", None).generate_json("s", "u", {})
