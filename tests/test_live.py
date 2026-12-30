"""Asks the real Gemini. Run with: pytest -m live"""

import re
import shutil

import pytest

from app.config import Settings
from app.llm.gemini import GeminiLLM
from tests.conftest import SAMPLE, System, apply_sample_changes

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def live(tmp_path_factory, embedder):
    settings = Settings()
    key = settings.gemini_api_key
    llm = GeminiLLM(settings.llm_model, settings.llm_thinking, key.get_secret_value() if key else None)
    folder = tmp_path_factory.mktemp("live") / "docs"
    shutil.copytree(SAMPLE / "drive_upload", folder)
    system = System(folder, folder.parent / "data", embedder, llm=llm)
    system.sync()
    return system


def check(result, patterns, sources, forbidden=()):
    for pattern in patterns:
        assert re.search(pattern, result["answer"], re.I), f"{pattern!r} not in {result}"
    for pattern in forbidden:
        assert not re.search(pattern, result["answer"], re.I), f"{pattern!r} in {result}"
    assert set(result["sources"]) == set(sources), result


@pytest.mark.parametrize("question, patterns, sources, forbidden", [
    ("What is our refund policy?", [r"\b14\b"], ["Refund_Policy.pdf"], [r"\b30 days", "365"]),
    ("What are our company policies on compliance?", ["gift", "retain|retention", "report", "training"], ["Compliance_Policy.docx"], []),
    ("How many earned leaves does an intern get?", [r"\b(6|six)\b"], ["Leave_Policy.docx"], []),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", [r"6,?400"], ["Travel_Expense_Policy.pdf"], []),
    ("What should I do if I lose my laptop?", ["helpdesk", r"\b(2|two) hours", "wipe", r"\b14\b", "police", "CISO"], ["IT_Security_SOP.txt"], []),
    ("What does SOP-SEC-014 cover?", ["laptop", "incident"], ["IT_Security_SOP.txt"], []),
    ("What is the annual learning budget?", [r"25,?000"], ["Employee_Handbook.pdf"], []),
    ("What are the payment terms with Kaveri Logistics?", [r"\b45 days"], ["Vendor_Agreement_Scanned.pdf"], []),
    ("When are supplier deliveries?", ["Tuesday", "Friday"], ["Supplier_Email.txt"], ["365"]),
    ("What is the CEO's salary?", ["could not find"], [], [r"1,20,00,000"]),
    ("What is our stock option policy?", ["could not find"], [], []),
])
def test_live_questions(live, question, patterns, sources, forbidden):
    check(live.ask(question), patterns, sources, forbidden)


def test_live_salary_for_hr(live):
    check(live.ask("What is the CEO's salary?", role="hr_leadership"), [r"1,20,00,000"], ["Leadership_Compensation.txt"])


def test_live_after_changes(live):  # runs last, because it changes the files
    apply_sample_changes(live.folder)
    live.sync()
    check(live.ask("What is our refund policy?"), [r"\b10 days"], ["Refund_Policy.pdf"], [r"\b14 days"])
    check(live.ask("What should I do if I lose my laptop?"), [r"\b(2|two) hours"], ["SOP-SEC-014.txt"])
    check(live.ask("How many earned leaves does an intern get?"), ["could not find"], [])
