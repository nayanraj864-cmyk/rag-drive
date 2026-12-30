"""Reads a folder on this computer. Used to test without Google Drive."""

import hashlib
import mimetypes
import os
from pathlib import Path

from app.connectors.base import ConnectorError, RemoteFile


class LocalConnector:
    source = "local"

    def __init__(self, root: Path):
        self.root = Path(root)

    def list_files(self) -> list[RemoteFile]:
        if not self.root.is_dir():
            raise ConnectorError(f"Local folder not found: {self.root}")

        def fail(error: OSError):
            raise error  # os.walk hides errors by default, which would look like deletions

        files = []
        try:
            for folder, subfolders, names in os.walk(self.root, onerror=fail):
                subfolders[:] = sorted(s for s in subfolders if not s.startswith("."))
                for name in sorted(n for n in names if not n.startswith(".")):
                    files.append(self._describe(Path(folder) / name))
        except OSError as error:
            raise ConnectorError(f"Could not list the local folder: {error}") from error
        return files

    def _describe(self, path: Path) -> RemoteFile:
        stat = path.stat()
        folder = path.parent.relative_to(self.root).as_posix()
        return RemoteFile(
            file_id=f"local-{stat.st_ino}",  # the inode survives a rename, like a Drive ID
            name=path.name,
            folder_path="" if folder == "." else folder,
            mime_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            revision=hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            size=stat.st_size,
        )

    def download(self, file: RemoteFile) -> bytes:
        try:
            return (self.root / file.path).read_bytes()
        except OSError as error:
            raise ConnectorError(f"Could not read the file: {error.strerror}") from error
