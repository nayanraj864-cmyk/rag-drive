"""Runs the real Google client library against a simulated Drive server."""

import json
import re
from urllib.parse import parse_qs, urlparse

import httplib2
import pytest
from googleapiclient.discovery import build

from app.connectors.base import DOCX, GOOGLE_DOC, ConnectorError
from app.connectors.gdrive import FOLDER, GoogleDriveConnector
from tests.conftest import KEYS, SAMPLE, System, counts


class FakeDrive:
    """Answers Drive v3 requests from a dictionary of items, two per page."""

    def __init__(self):
        self.items = {"root": {"id": "root", "name": "Root", "mimeType": FOLDER, "trashed": False}}
        self.fail_on = None
        self.requests = []

    def put(self, id, name, mime, parent="root", content=b"", **fields):
        item = {"id": id, "name": name, "mimeType": mime, "parent": parent, "content": content,
                "trashed": False, "modifiedTime": "2026-01-01T00:00:00Z", **fields}
        if mime not in (FOLDER, GOOGLE_DOC):
            item |= {"md5Checksum": str(hash(content)), "size": str(len(content))}
        self.items[id] = item

    def request(self, uri, method="GET", body=None, headers=None, **_):
        url = urlparse(uri)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        self.requests.append((url.path, query))
        assert method == "GET"  # read-only
        if self.fail_on and self.fail_on in uri:
            return httplib2.Response({"status": 403}), b"{}"
        parts = url.path.split("/files")[1].strip("/").split("/")
        if parts == [""]:
            return self._json(self._list(query))
        item = self.items.get(parts[0])
        if item is None:
            return httplib2.Response({"status": 404}), b"{}"
        if parts[1:] == ["export"]:
            assert query["mimeType"] == DOCX and item["mimeType"] == GOOGLE_DOC
        elif query.get("alt") != "media":
            return self._json({key: item[key] for key in ("id", "mimeType", "trashed")})
        content = item["content"]
        return httplib2.Response({"status": 200, "content-length": str(len(content))}), content

    def _list(self, query):
        assert query["supportsAllDrives"] == query["includeItemsFromAllDrives"] == "true"
        parent = re.fullmatch(r"'(.+)' in parents and trashed = false", query["q"]).group(1)
        found = [i for i in self.items.values() if i.get("parent") == parent and not i["trashed"]]
        start = int(query.get("pageToken", 0))
        page = {"files": [{k: v for k, v in i.items() if k not in ("content", "parent")} for i in found[start:start + 2]]}
        if start + 2 < len(found):
            page["nextPageToken"] = str(start + 2)
        return page

    @staticmethod
    def _json(value):
        return httplib2.Response({"status": 200, "content-type": "application/json"}), json.dumps(value).encode()


@pytest.fixture
def drive():
    return FakeDrive()


@pytest.fixture
def connector(drive, tmp_path):
    service = build("drive", "v3", http=drive, static_discovery=True)
    return GoogleDriveConnector("root", tmp_path / "unused.json", service)


def test_lists_all_pages_and_subfolders(drive, connector):
    for number in range(5):
        drive.put(f"f{number}", f"{number}.txt", "text/plain")
    drive.put("hr", "HR", FOLDER)
    drive.put("deep", "Forms", FOLDER, "hr")
    drive.put("leave", "Leave", GOOGLE_DOC, "deep")
    drive.put("gone", "gone.txt", "text/plain", trashed=True)
    files = connector.list_files()
    assert [file.path for file in files] == ["0.txt", "1.txt", "2.txt", "3.txt", "4.txt", "HR/Forms/Leave"]
    assert files[-1].kind == "docx"


def test_downloads_files_and_exports_google_docs(drive, connector):
    drive.put("pdf", "a.pdf", "application/pdf", content=b"pdf bytes")
    drive.put("doc", "b", GOOGLE_DOC, content=b"docx bytes")
    assert [connector.download(file) for file in connector.list_files()] == [b"pdf bytes", b"docx bytes"]


@pytest.mark.parametrize("problem", ["subfolder fails", "root not shared", "root trashed"])
def test_any_listing_problem_is_an_error_not_an_empty_list(drive, connector, problem):
    drive.put("hr", "HR", FOLDER)
    if problem == "subfolder fails":
        drive.fail_on = "hr%27"
    elif problem == "root not shared":
        del drive.items["root"]
    else:
        drive.items["root"]["trashed"] = True
    with pytest.raises(ConnectorError):
        connector.list_files()


def test_missing_setup_gives_a_clear_message(tmp_path):
    with pytest.raises(ConnectorError, match="GDRIVE_FOLDER_ID"):
        GoogleDriveConnector("", tmp_path / "key.json").list_files()
    with pytest.raises(ConnectorError, match="key file not found"):
        GoogleDriveConnector("x", tmp_path / "key.json").list_files()


def test_full_sync_from_drive(drive, connector, tmp_path, embedder):
    leave = (SAMPLE / "drive_upload/HR/Leave_Policy.docx").read_bytes()
    drive.put("hr", "HR", FOLDER)
    drive.put("leave", "Leave_Policy", GOOGLE_DOC, "hr", leave)
    drive.put("sop", "IT_Security_SOP.txt", "text/plain", content=b"SOP-SEC-014: Laptop loss\nReport it in 2 hours.")
    drive.put("sheet", "Budget", "application/vnd.google-apps.spreadsheet")
    system = System(tmp_path, tmp_path / "data", embedder, connector=connector)
    report = system.sync()
    assert counts(report) == {"added": 2, "skipped": 1}
    assert report["skipped_files"] == [{"file": "Budget", "reason": "unsupported file type"}]
    assert system.ask("How many earned leaves does an intern get?", "Intern")["sources"] == ["Leave_Policy"]

    # Renaming a Google Doc also changes its modified time: still only a rename.
    drive.items["leave"] |= {"name": "Leave_Rules", "modifiedTime": "2026-02-02T00:00:00Z"}
    assert counts(system.sync()) == {"renamed": 1, "unchanged": 1, "skipped": 1}
    drive.items["leave"]["trashed"] = True
    assert counts(system.sync()) == {"deleted": 1, "unchanged": 1, "skipped": 1}

    del drive.items["root"]  # the folder is no longer shared
    response = system.client.post("/sync-drive", headers={"X-API-Key": KEYS["admin"]})
    assert response.status_code == 502
    assert system.ask("What if I lose my laptop?", "2 hours")["sources"] == ["IT_Security_SOP.txt"]
