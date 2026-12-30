"""Shared test tools."""

import json
import re
import shutil
from datetime import date
from pathlib import Path
from xml.sax.saxutils import unescape

import pytest
from fastapi.testclient import TestClient

from app.api.main import build_services, create_app
from app.config import Settings
from app.connectors.local import LocalConnector
from app.embedding.sentence_transformer import SentenceTransformerEmbedder

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "sample_data"
TODAY = date(2026, 12, 29)  # fixed, so that the tests don't change with the calendar
KEYS = {role: f"test-key-for-{role}" for role in ("employee", "hr_leadership", "admin")}


class OracleLLM:
    """Stands in for Gemini. A test tells it which fact answers the question; it can
    only quote that fact if retrieval really put it in the prompt."""

    def __init__(self):
        self.fact: str | None = None
        self.prompt = ""
        self.calls = 0

    def generate_json(self, system: str, user: str, schema: dict) -> str:
        self.calls += 1
        self.prompt = user
        citations = []
        for number, text in re.findall(r'<document id="(\d+)".*?>\n(.*?)\n</document>', user, re.S):
            for line in unescape(text).splitlines():
                if self.fact and re.search(self.fact, line):
                    citations.append({"document_id": int(number), "quote": line})
        answer = " ".join(citation["quote"] for citation in citations)
        return json.dumps({"answer_found": bool(citations), "answer": answer, "citations": citations})


class System:
    """The whole application, running on a temporary copy of the sample files."""

    def __init__(self, folder: Path, data: Path, embedder, llm=None, connector=None, **settings):
        self.folder, self.data, self.embedder = folder, data, embedder
        self.llm = llm or OracleLLM()
        self.connector = connector or LocalConnector(folder)
        self.today = TODAY
        self.settings = Settings(
            _env_file=None, data_dir=data, access_config=ROOT / "config/access.yaml",
            api_keys=",".join(f"{key}:{role}" for role, key in KEYS.items()), **settings,
        )
        self.restart()

    def restart(self) -> None:
        self.services = build_services(
            self.settings, self.connector, self.embedder, self.llm, today=lambda: self.today
        )
        self.client = TestClient(create_app(self.services))

    def sync(self) -> dict:
        response = self.client.post("/sync-drive", headers={"X-API-Key": KEYS["admin"]})
        assert response.status_code == 200, response.text
        return response.json()

    def ask(self, query: str, fact: str | None = None, role: str = "employee", **filters) -> dict:
        self.llm.fact = fact
        body = {"query": query, "filters": filters} if filters else {"query": query}
        response = self.client.post("/ask", json=body, headers={"X-API-Key": KEYS[role]})
        assert response.status_code == 200, response.text
        return response.json()


def counts(report: dict) -> dict:
    """The non-zero counts of a sync report."""
    return {name: value for name, value in report.items() if isinstance(value, int) and value}


def apply_sample_changes(folder: Path) -> None:
    """The three changes from sample_data/sync_changes/INSTRUCTIONS.txt."""
    new_policy = (SAMPLE / "sync_changes/Refund_Policy.pdf").read_bytes()
    (folder / "Policies/Refund_Policy.pdf").write_bytes(new_policy)
    (folder / "SOPs/IT_Security_SOP.txt").rename(folder / "SOPs/SOP-SEC-014.txt")
    (folder / "HR/Leave_Policy.docx").unlink()


@pytest.fixture(scope="session")
def embedder():
    return SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")


@pytest.fixture
def system(tmp_path, embedder):
    """The application on the full sample folder, not synced yet."""
    folder = tmp_path / "docs"
    shutil.copytree(SAMPLE / "drive_upload", folder)
    return System(folder, tmp_path / "data", embedder)


@pytest.fixture
def small(tmp_path, embedder):
    """The application on an empty folder, for tests that write their own files."""
    folder = tmp_path / "docs"
    folder.mkdir()
    return System(folder, tmp_path / "data", embedder)
