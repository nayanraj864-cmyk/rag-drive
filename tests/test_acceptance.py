"""The assignment's questions, without the real LLM.

These tests check everything except Gemini's own reading: that the right facts reach
the prompt, that wrong ones don't, and that sources and refusals work.
tests/test_live.py asks the same questions with the real Gemini.
"""

import shutil

import pytest

from tests.conftest import KEYS, SAMPLE, System, apply_sample_changes, counts

@pytest.fixture(scope="module")
def synced(tmp_path_factory, embedder):
    """One synced index, shared by the tests that only ask questions."""
    folder = tmp_path_factory.mktemp("shared") / "docs"
    shutil.copytree(SAMPLE / "drive_upload", folder)
    system = System(folder, folder.parent / "data", embedder)
    system.sync()
    return system


SOP_FACTS = ["2 hours", "wipes the device", "14 characters", "police report", "CISO"]

QUESTIONS = [
    # question, the fact that answers it, expected source, text that must not be in the prompt
    ("What is our refund policy?", r"refund within 14 days", "Refund_Policy.pdf", ["within 30 days of delivery", "365"]),
    ("How many earned leaves does an intern get?", r"Intern; Earned: 6", "Leave_Policy.docx", []),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", r"G7, Tier 2; Hotel \(INR\): 6400", "Travel_Expense_Policy.pdf", []),
    ("What should I do if I lose my laptop?", r"within 2 hours", "IT_Security_SOP.txt", []),
    ("What does SOP-SEC-014 cover?", r"laptop", "IT_Security_SOP.txt", []),
    ("What is the annual learning budget?", r"INR 25,000 per employee", "Employee_Handbook.pdf", []),
    ("What are the payment terms with Kaveri Logistics?", r"45 days from invoice", "Vendor_Agreement_Scanned.pdf", []),
    ("When are supplier deliveries?", r"every Tuesday and Friday", "Supplier_Email.txt", ["365"]),
]


@pytest.mark.parametrize("question, fact, source, forbidden", QUESTIONS, ids=[q[2] + str(i) for i, q in enumerate(QUESTIONS)])
def test_questions(synced, question, fact, source, forbidden):
    assert synced.ask(question, fact)["sources"] == [source]
    assert not [text for text in forbidden if text in synced.llm.prompt]
    if source == "IT_Security_SOP.txt":
        assert all(text in synced.llm.prompt for text in SOP_FACTS)


def test_first_sync_counts(system):
    report = system.sync()
    assert counts(report) == {"added": 12, "skipped": 4}
    assert {issue["file"]: issue["reason"] for issue in report["skipped_files"]} == {
        "Edge_Cases/Board_Minutes_Locked.pdf": "password-protected PDF",
        "Edge_Cases/Corrupt_Report.pdf": "corrupt PDF",
        "Edge_Cases/Empty_Notes.txt": "empty file",
        "Edge_Cases/Office_Photo.png": "unsupported file type",
    }


def test_compliance_question_gets_all_four_sections(synced):
    synced.ask("What are our company policies on compliance?")
    for section in ("Gifts", "Data retention", "Reporting", "Training"):
        assert f"Compliance Policy &gt; {section}" in synced.llm.prompt


def test_salary_and_stock_options(synced):
    refusal = synced.ask("What is our stock option policy?", "[Ss]tock option")
    assert refusal["sources"] == []
    assert synced.ask("What is the CEO's salary?", "Chief Executive") == refusal  # gives nothing away
    allowed = synced.ask("What is the CEO's salary?", "Chief Executive", "hr_leadership")
    assert "INR 1,20,00,000" in allowed["answer"] and allowed["sources"] == ["Leadership_Compensation.txt"]


def test_older_version_only_when_asked(synced):
    old = synced.ask("What was the refund window in version 1.0?", "within 30 days of delivery")
    assert old["sources"] == ["Refund_Policy_2024.pdf"]
    assert 'version="1.0"' in synced.llm.prompt and 'status="not current"' in synced.llm.prompt


def test_changes_after_the_second_sync(system):
    system.sync()
    laptop = "What should I do if I lose my laptop?"
    assert system.ask(laptop, "2 hours")["sources"] == ["IT_Security_SOP.txt"]  # now cached
    apply_sample_changes(system.folder)
    report = system.sync()
    assert counts(report) == {"updated": 1, "renamed": 1, "deleted": 1, "unchanged": 9, "skipped": 4}

    assert "within 10 days" in system.ask("What is our refund policy?", "refund within")["answer"]
    assert "within 14 days" not in system.llm.prompt
    assert system.ask(laptop, "2 hours")["sources"] == ["SOP-SEC-014.txt"]
    assert "IT_Security_SOP" not in system.llm.prompt
    assert system.ask("How many earned leaves does an intern get?", "Intern")["sources"] == []
    assert "Earned" not in system.llm.prompt

    ids = system.services.store.db.chunk_ids()
    assert counts(system.sync()) == {"unchanged": 11, "skipped": 4}
    assert system.services.store.db.chunk_ids() == ids


def test_health_needs_no_key_and_shows_no_details(synced):
    response = synced.client.get("/health")
    assert response.json() == {"status": "ok"} and KEYS["admin"] not in response.text
