"""Reads a Google Drive folder with a read-only service account."""

import io
from pathlib import Path

from google.auth.exceptions import GoogleAuthError
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from app.connectors.base import DOCX, GOOGLE_DOC, ConnectorError, RemoteFile

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER = "application/vnd.google-apps.folder"
_RETRIES = 3  # the Google client waits and retries on rate limits and server errors
_ERRORS = (HttpError, GoogleAuthError, OSError)


class GoogleDriveConnector:
    source = "gdrive"

    def __init__(self, folder_id: str, key_file: Path, service=None):
        self.folder_id = folder_id
        self.key_file = key_file
        self._service = service  # tests pass a fake one

    def _drive(self):
        if self._service is None:
            if not self.folder_id:
                raise ConnectorError("GDRIVE_FOLDER_ID is missing in .env")
            if not self.key_file.is_file():
                raise ConnectorError("Service account key file not found. Check GOOGLE_SERVICE_ACCOUNT_FILE in .env")
            try:
                credentials = service_account.Credentials.from_service_account_file(
                    str(self.key_file), scopes=SCOPES
                )
            except ValueError as error:
                raise ConnectorError("The service account key file is not valid") from error
            self._service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        return self._service

    def list_files(self) -> list[RemoteFile]:
        try:
            self._check_root()
            files = []
            folders = [(self.folder_id, "")]
            seen = {self.folder_id}
            while folders:
                folder_id, path = folders.pop()
                for item in self._children(folder_id):
                    if item["mimeType"] != FOLDER:
                        files.append(self._describe(item, path))
                    elif item["id"] not in seen:
                        seen.add(item["id"])
                        folders.append((item["id"], f"{path}/{item['name']}".lstrip("/")))
            return sorted(files, key=lambda file: file.path)
        except _ERRORS as error:
            raise ConnectorError(f"Could not list Google Drive: {_reason(error)}") from error

    def _check_root(self) -> None:
        """Drive returns an empty list, not an error, for a folder we can't see.
        Without this check, un-sharing the folder would wipe the whole index."""
        root = self._drive().files().get(
            fileId=self.folder_id, fields="id, mimeType, trashed", supportsAllDrives=True
        ).execute(num_retries=_RETRIES)
        if root.get("trashed") or root["mimeType"] != FOLDER:
            raise ConnectorError("GDRIVE_FOLDER_ID is not an active Drive folder")

    def _children(self, folder_id: str):
        token = None
        while True:
            page = self._drive().files().list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, incompleteSearch, files(id, name, mimeType, modifiedTime, md5Checksum, size)",
                pageSize=1000,
                pageToken=token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            ).execute(num_retries=_RETRIES)
            if page.get("incompleteSearch"):
                raise ConnectorError("Google Drive returned an incomplete file list")
            yield from page.get("files", [])
            token = page.get("nextPageToken")
            if not token:
                return

    @staticmethod
    def _describe(item: dict, folder_path: str) -> RemoteFile:
        return RemoteFile(
            file_id=item["id"],
            # "/" is allowed in Drive names, but would look like a folder in our paths
            name=item["name"].replace("/", "_"),
            folder_path=folder_path,
            mime_type=item["mimeType"],
            # Google Docs have no checksum. Their modified time changes too often (for
            # example on a rename), so the sync also compares the extracted text.
            revision=item.get("md5Checksum") or item["modifiedTime"],
            size=int(item.get("size", 0)),
        )

    def download(self, file: RemoteFile) -> bytes:
        files = self._drive().files()
        if file.mime_type == GOOGLE_DOC:
            request = files.export_media(fileId=file.file_id, mimeType=DOCX)
        else:
            request = files.get_media(fileId=file.file_id, supportsAllDrives=True)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        try:
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=_RETRIES)
        except _ERRORS as error:
            if isinstance(error, HttpError) and error.resp.status == 416:
                return b""  # Drive's reply when asked for the first bytes of an empty file
            raise ConnectorError(f"Could not download the file: {_reason(error)}") from error
        return buffer.getvalue()


def _reason(error: Exception) -> str:
    """A short reason that never includes request URLs, tokens or key contents."""
    if isinstance(error, HttpError):
        hint = {403: ", access denied", 404: ", not found or not shared with the service account"}
        return f"HTTP {error.resp.status}{hint.get(error.resp.status, '')}"
    return type(error).__name__
