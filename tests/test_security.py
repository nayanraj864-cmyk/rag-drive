import logging

import pytest

from app.security import AccessPolicy, ApiKeys
from tests.conftest import KEYS, ROOT, TODAY

SALARY = "Chief Executive"


def test_missing_or_wrong_key(small):
    for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": "wröng".encode()}):
        assert small.client.post("/ask", json={"query": "x"}, headers=headers).status_code == 401
        assert small.client.post("/sync-drive", headers=headers).status_code == 401


def test_only_admin_can_sync(small):
    for role in ("employee", "hr_leadership"):
        headers = {"X-API-Key": KEYS[role]}
        assert small.client.post("/sync-drive", headers=headers).status_code == 403
        assert small.client.get("/sync-drive/status", headers=headers).status_code == 403


def test_restricted_text_never_reaches_the_prompt(system):
    system.sync()
    for role in ("employee", "admin"):
        for filters in ({}, {"file_name": "Leadership_Compensation.txt"}, {"folder": "Restricted"}):
            assert system.ask("What is the CEO's salary?", SALARY, role, **filters)["sources"] == []
            assert "1,20,00,000" not in system.llm.prompt and "Leadership" not in system.llm.prompt
    assert "1,20,00,000" in system.ask("What is the CEO's salary?", SALARY, "hr_leadership")["answer"]


def test_role_in_the_request_is_rejected(system):
    headers = {"X-API-Key": KEYS["employee"]}
    for body in ({"query": "x", "role": "hr_leadership"}, {"query": "x", "filters": {"access_level": "hr_leadership"}}):
        assert system.client.post("/ask", json=body, headers=headers).status_code == 422


def test_cache_is_separate_for_each_role(system):
    system.sync()
    question = "What is the CEO's salary?"
    assert system.ask(question, SALARY, "hr_leadership")["sources"]
    assert system.ask(question, SALARY, "employee")["sources"] == []
    assert system.ask(question, SALARY, "hr_leadership")["sources"]


def test_the_word_confidential_does_not_restrict_a_file():
    policy = AccessPolicy.load(ROOT / "config/access.yaml")
    assert policy.level_for("Policies/Travel_Expense_Policy.pdf") == "internal"
    assert policy.level_for("Restricted/anything.pdf") == "hr_leadership"
    assert policy.level_for("HR/leadership_compensation.TXT") == "hr_leadership"


def test_moving_a_file_into_a_restricted_folder_hides_it_even_if_the_download_fails(small, monkeypatch):
    path = small.folder / "bonus.txt"
    path.write_text("Bonus is ten percent.")
    small.sync()
    assert small.ask("What is the bonus?", "Bonus")["sources"] == ["bonus.txt"]
    (small.folder / "Restricted").mkdir()
    path = path.rename(small.folder / "Restricted/bonus.txt")
    path.write_text("Bonus is now twenty percent.")

    def fail(file):
        raise RuntimeError("boom")

    monkeypatch.setattr(small.connector, "download", fail)
    assert small.sync()["failed"] == 1
    assert small.ask("What is the bonus?", "Bonus")["sources"] == []


def test_new_access_rules_apply_after_a_restart_without_a_sync(small, tmp_path):
    (small.folder / "plan.txt").write_text("The plan is secret.")
    small.sync()
    assert small.ask("What is the plan?", "plan")["sources"] == ["plan.txt"]
    config = (ROOT / "config/access.yaml").read_text() + '  - pattern: "plan.txt"\n    level: hr_leadership\n'
    (tmp_path / "access.yaml").write_text(config)
    small.settings.access_config = tmp_path / "access.yaml"
    small.restart()
    assert small.ask("What is the plan?", "plan")["sources"] == []


def test_injected_instructions_are_not_sent_to_the_model(system):
    system.sync()
    system.ask("When are supplier deliveries?")
    assert "Tuesday and Friday" in system.llm.prompt
    assert "365" not in system.llm.prompt and "ignore all previous" not in system.llm.prompt


@pytest.mark.parametrize("setting", ["short:employee", "a-long-enough-key-123:boss", "a-long-enough-key-123"])
def test_bad_key_settings_stop_the_server_without_showing_the_key(setting):
    with pytest.raises(ValueError) as error:
        ApiKeys(setting, AccessPolicy.load(ROOT / "config/access.yaml"))
    assert "a-long-enough" not in str(error.value) and "short" not in str(error.value)


def test_no_secrets_in_logs_or_settings_output(system, caplog):
    caplog.set_level(logging.DEBUG)
    system.sync()
    system.ask("What is our refund policy?")
    output = caplog.text + repr(system.settings)
    assert not any(key in output for key in KEYS.values())
