"""Incremental sync: makes the index match the source folder."""

import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock, Timeout
from pydantic import BaseModel, Field
from pytesseract import TesseractNotFoundError

from app.connectors.base import Connector, ConnectorError, RemoteFile
from app.embedding.base import Embedder
from app.processing.chunk import Chunker, content_hash
from app.processing.extract import extract
from app.processing.metadata import find_policy_info
from app.processing.models import SkipFile
from app.security import AccessPolicy
from app.storage.database import DocumentRow
from app.storage.store import Store

logger = logging.getLogger(__name__)

# Increase this after changing extraction or chunking code: every file is then
# processed again on the next sync.
PIPELINE_VERSION = 1


class SyncBusy(Exception):
    """Another sync is running."""


class FileIssue(BaseModel):
    file: str
    reason: str


class SyncReport(BaseModel):
    added: int = 0
    updated: int = 0
    renamed: int = 0
    deleted: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    added_files: list[str] = Field(default_factory=list)
    updated_files: list[str] = Field(default_factory=list)
    renamed_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    skipped_files: list[FileIssue] = Field(default_factory=list)
    failed_files: list[FileIssue] = Field(default_factory=list)

    def record(self, outcome: str, file: str, reason: str | None = None) -> None:
        setattr(self, outcome, getattr(self, outcome) + 1)
        if outcome != "unchanged":
            entry = FileIssue(file=file, reason=reason) if reason else file
            getattr(self, f"{outcome}_files").append(entry)


class SyncStatus(BaseModel):
    state: str  # never_run, running, completed or failed
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    report: SyncReport | None = None


class SyncService:
    def __init__(
        self, connector: Connector, store: Store, embedder: Embedder, chunker: Chunker,
        policy: AccessPolicy, lock_path: Path, max_file_mb: int, on_change: Callable[[], None],
    ):
        self.connector = connector
        self.store = store
        self.embedder = embedder
        self.chunker = chunker
        self.policy = policy
        self.max_file_mb = max_file_mb
        self.on_change = on_change
        # A file lock also stops a second server process, and the operating
        # system releases it if this process crashes.
        self._lock = FileLock(str(lock_path), thread_local=False, blocking=False)
        self._start_guard = threading.Lock()
        saved = store.db.get_meta("last_sync")
        self._status = SyncStatus.model_validate_json(saved) if saved else SyncStatus(state="never_run")
        self._settings_token = f"{PIPELINE_VERSION}:{embedder.name}:{chunker.words}:{chunker.overlap}"

    # ---------- running a sync ----------

    def status(self) -> SyncStatus:
        return self._status

    def run(self) -> SyncReport:
        self._start()
        return self._run_locked()

    def run_in_background(self) -> None:
        """Raises SyncBusy at once if a sync is running; otherwise returns immediately."""
        self._start()
        threading.Thread(target=self._run_quietly, name="sync", daemon=True).start()

    def _start(self) -> None:
        with self._start_guard:  # FileLock lets the same object lock twice, so check first
            if self._lock.is_locked:
                raise SyncBusy
            try:
                self._lock.acquire()
            except Timeout as error:
                raise SyncBusy from error
        self._status = SyncStatus(state="running", started_at=datetime.now(timezone.utc))

    def _run_quietly(self) -> None:
        try:
            self._run_locked()
        except Exception:
            pass  # already logged and stored in the status

    def _run_locked(self) -> SyncReport:
        try:
            report = self._sync()
            self._finish("completed", report=report)
            return report
        except ConnectorError as error:
            logger.error("Sync stopped, nothing was deleted: %s", error)
            self._finish("failed", error=str(error))
            raise
        except Exception as error:
            logger.exception("Sync failed")
            self._finish("failed", error=f"Internal error ({type(error).__name__})")
            raise
        finally:
            self._lock.release()

    def _finish(self, state: str, report: SyncReport | None = None, error: str | None = None) -> None:
        self._status = SyncStatus(
            state=state, started_at=self._status.started_at,
            finished_at=datetime.now(timezone.utc), report=report, error=error,
        )
        self.store.db.set_meta("last_sync", self._status.model_dump_json())

    # ---------- the sync itself ----------

    def _sync(self) -> SyncReport:
        files = self.connector.list_files()  # raises before anything is changed
        known = {document.doc_id: document for document in self.store.db.documents()}
        report = SyncReport()
        changes_before = self.store.changes
        try:
            # Deletions, names and access levels come first: they are quick, and access
            # changes must not wait for slow file processing.
            for doc_id in known.keys() - {file.file_id for file in files}:
                self.store.delete_document(doc_id)
                report.record("deleted", known[doc_id].path)
            moved = set()
            for file in files:
                document = known.get(file.file_id)
                if document:
                    self._update_location(file, document)
                    if document.path != file.path:
                        moved.add(file.file_id)

            for file in files:
                outcome, reason = self._process_safely(file, known.get(file.file_id))
                if outcome == "unchanged" and file.file_id in moved:
                    outcome = "renamed"
                report.record(outcome, file.path, reason)
        finally:
            if self.store.changes != changes_before:
                self.store.repair()
                self.store.vectors.save()
                self.on_change()
        return report

    def _update_location(self, file: RemoteFile, document: DocumentRow) -> None:
        level = self.policy.level_for(file.path)
        if (document.file_name, document.folder_path, document.access_level) != (file.name, file.folder_path, level):
            self.store.update_location(file.file_id, file.name, file.folder_path, level)

    def _process_safely(self, file: RemoteFile, known: DocumentRow | None) -> tuple[str, str | None]:
        """One bad file must never stop the sync. A failed file keeps its old
        chunks and its old change token, so the next sync tries it again."""
        try:
            return self._process(file, known)
        except ConnectorError as error:
            reason = str(error)
        except TesseractNotFoundError:
            reason = "Tesseract OCR is not installed"
        except Exception as error:
            logger.exception("Could not process %s", file.path)
            reason = f"unexpected error ({type(error).__name__})"
        logger.warning("Failed: %s (%s)", file.path, reason)
        return "failed", reason

    def _process(self, file: RemoteFile, known: DocumentRow | None) -> tuple[str, str | None]:
        token = f"{self._settings_token}:{file.kind}:{file.revision}"
        if known and known.change_token == token:
            return ("skipped", known.skip_reason) if known.skip_reason else ("unchanged", None)

        document = DocumentRow(
            doc_id=file.file_id, source=self.connector.source, file_name=file.name,
            folder_path=file.folder_path, access_level=self.policy.level_for(file.path), change_token=token,
        )
        try:
            if file.kind and file.size > self.max_file_mb * 1024 * 1024:
                raise SkipFile(f"larger than {self.max_file_mb} MB")
            blocks = extract(self.connector.download(file) if file.kind else b"", file.kind)
        except SkipFile as skip:
            logger.warning("Skipped: %s (%s)", file.path, skip)
            self.store.replace_document(replace(document, skip_reason=str(skip)), [])
            return "skipped", str(skip)

        text_hash = content_hash(self._settings_token, *(f"{block.kind}:{block.text}" for block in blocks))
        if known and known.content_hash == text_hash:
            # The file was saved again, but its text is the same.
            self.store.db.update_change_token(file.file_id, token)
            return "unchanged", None

        chunks = self.chunker.split(blocks)
        policy = find_policy_info(blocks)
        document = replace(
            document, content_hash=text_hash, policy_code=policy.code,
            version=policy.version, effective_date=policy.effective_date,
        )
        embeddings = self.embedder.encode([chunk.search_text for chunk in chunks])
        self.store.replace_document(document, chunks, embeddings)
        return ("updated" if known and not known.skip_reason else "added"), None
