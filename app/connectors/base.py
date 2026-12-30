"""The interface every document source implements."""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Protocol

GOOGLE_DOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

_KIND_BY_MIME = {"application/pdf": "pdf", "text/plain": "txt", DOCX: "docx", GOOGLE_DOC: "docx"}
_KIND_BY_SUFFIX = {".pdf": "pdf", ".txt": "txt", ".docx": "docx"}


class ConnectorError(Exception):
    """The source could not be listed or a file could not be downloaded."""


@dataclass(frozen=True)
class RemoteFile:
    file_id: str  # stays the same when the file is renamed or edited
    name: str
    folder_path: str  # "" for the top folder, else e.g. "HR/Policies"
    mime_type: str
    revision: str  # changes whenever the content may have changed
    size: int = 0

    @property
    def path(self) -> str:
        return f"{self.folder_path}/{self.name}" if self.folder_path else self.name

    @property
    def kind(self) -> str | None:
        """pdf, txt or docx; None when the file type is unsupported."""
        suffix = PurePosixPath(self.name).suffix.lower()
        return _KIND_BY_MIME.get(self.mime_type) or _KIND_BY_SUFFIX.get(suffix)


class Connector(Protocol):
    source: str

    def list_files(self) -> list[RemoteFile]:
        """Return every file, or raise ConnectorError. Never a partial list."""

    def download(self, file: RemoteFile) -> bytes: ...
