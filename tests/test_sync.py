import threading

import pytest

from app.connectors.base import ConnectorError
from tests.conftest import KEYS, counts

ADMIN = {"X-API-Key": KEYS["admin"]}


def write(system, name, text):
    path = system.folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_add_edit_rename_delete(small, monkeypatch):
    write(small, "a.txt", "The office opens at nine.")
    write(small, "b.txt", "Parking is free.")
    assert counts(small.sync()) == {"added": 2}

    calls = []
    real = small.connector.download
    monkeypatch.setattr(small.connector, "download", lambda file: calls.append(file.name) or real(file))
    assert counts(small.sync()) == {"unchanged": 2}
    assert calls == []  # nothing is even downloaded

    write(small, "a.txt", "The office opens at ten.")
    assert counts(small.sync()) == {"updated": 1, "unchanged": 1}
    assert "ten" in small.ask("When does the office open?", "opens")["answer"]
    assert "nine" not in small.llm.prompt

    calls.clear()
    (small.folder / "b.txt").rename(small.folder / "parking.txt")
    report = small.sync()
    assert counts(report) == {"renamed": 1, "unchanged": 1} and report["renamed_files"] == ["parking.txt"]
    assert calls == []
    assert small.ask("Is parking free?", "Parking")["sources"] == ["parking.txt"]

    (small.folder / "parking.txt").unlink()
    assert counts(small.sync()) == {"deleted": 1, "unchanged": 1}
    assert small.ask("Is parking free?", "Parking")["sources"] == []
    assert small.services.store.is_consistent()


def test_file_moved_to_another_folder_counts_as_renamed(small):
    write(small, "a.txt", "Text.")
    small.sync()
    (small.folder / "New").mkdir()
    (small.folder / "a.txt").rename(small.folder / "New/a.txt")
    assert counts(small.sync()) == {"renamed": 1}


def test_saving_again_without_text_changes_is_unchanged(small):
    write(small, "a.txt", "Same text.")
    small.sync()
    write(small, "a.txt", "Same   text.\n")
    ids = small.services.store.db.chunk_ids()
    assert counts(small.sync()) == {"unchanged": 1}
    assert small.services.store.db.chunk_ids() == ids


def test_failed_listing_deletes_nothing(small, monkeypatch):
    write(small, "a.txt", "The office opens at nine.")
    small.sync()

    def fail():
        raise ConnectorError("Drive is down")

    monkeypatch.setattr(small.connector, "list_files", fail)
    response = small.client.post("/sync-drive", headers=ADMIN)
    assert response.status_code == 502
    assert len(small.services.store.db.documents()) == 1
    assert small.services.sync.status().state == "failed"
    monkeypatch.undo()
    assert counts(small.sync()) == {"unchanged": 1}  # and the lock was released


def test_one_failing_download_does_not_stop_the_sync_and_is_retried(small, monkeypatch):
    write(small, "a.txt", "Version one.")
    small.sync()
    write(small, "a.txt", "Version two.")
    write(small, "b.txt", "Another file.")
    real = small.connector.download

    def download(file):
        if file.name == "a.txt":
            raise ConnectorError("HTTP 500")
        return real(file)

    monkeypatch.setattr(small.connector, "download", download)
    report = small.sync()
    assert counts(report) == {"added": 1, "failed": 1}
    assert report["failed_files"] == [{"file": "a.txt", "reason": "HTTP 500"}]
    assert small.ask("Which version?", "Version")["answer"] == "Version one."  # old text is kept
    monkeypatch.undo()
    assert counts(small.sync()) == {"updated": 1, "unchanged": 1}


def test_file_that_becomes_empty_loses_its_chunks(small):
    write(small, "a.txt", "Some text.")
    small.sync()
    write(small, "a.txt", "")
    assert counts(small.sync()) == {"skipped": 1}
    assert small.services.store.db.chunk_ids() == set()


def test_oversized_file_is_skipped(small, monkeypatch):
    monkeypatch.setattr(small.services.sync, "max_file_mb", 0)
    write(small, "a.txt", "Some text.")
    assert small.sync()["skipped_files"] == [{"file": "a.txt", "reason": "larger than 0 MB"}]


def test_second_sync_is_refused_and_background_sync_reports_status(small, monkeypatch):
    write(small, "a.txt", "Some text.")
    started, release = threading.Event(), threading.Event()
    real = small.connector.list_files

    def slow_list():
        started.set()
        release.wait(10)
        return real()

    monkeypatch.setattr(small.connector, "list_files", slow_list)
    post = lambda query="": small.client.post(f"/sync-drive{query}", headers=ADMIN)
    status = lambda: small.client.get("/sync-drive/status", headers=ADMIN).json()
    assert status()["state"] == "never_run"
    response = post("?background=true")
    assert response.status_code == 202 and response.json()["state"] == "running"
    assert started.wait(5)
    assert post().status_code == 409 and post("?background=true").status_code == 409
    assert status()["state"] == "running"
    release.set()
    for thread in threading.enumerate():
        if thread.name == "sync":
            thread.join(10)
    assert status()["state"] == "completed" and status()["report"]["added"] == 1


def test_lock_also_stops_another_process(small):
    from filelock import FileLock

    with FileLock(str(small.data / "sync.lock")):  # a separate lock object acts like another process
        assert small.client.post("/sync-drive", headers=ADMIN).status_code == 409
    assert counts(small.sync()) == {}


def test_index_and_last_status_survive_a_restart(small):
    write(small, "a.txt", "The office opens at nine.")
    small.sync()
    small.restart()
    assert small.services.sync.status().report.added == 1
    assert small.ask("When does the office open?", "opens")["sources"] == ["a.txt"]
    assert counts(small.sync()) == {"unchanged": 1}


@pytest.mark.parametrize("name", [".hidden.txt", ".git/config.txt"])
def test_hidden_files_are_ignored(small, name):
    write(small, name, "secret")
    assert counts(small.sync()) == {}
