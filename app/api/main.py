"""The web API."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import Settings
from app.connectors.base import Connector, ConnectorError
from app.embedding.base import Embedder
from app.llm.base import LLM, LLMError
from app.processing.chunk import Chunker
from app.search.answer import Answer, AnswerCache, AnswerService
from app.search.retriever import Filters, Retriever
from app.security import AccessPolicy, ApiKeys, Role
from app.storage.database import Database
from app.storage.store import Store
from app.storage.vector_store import FaissVectorStore
from app.sync import SyncBusy, SyncReport, SyncService, SyncStatus

logger = logging.getLogger(__name__)


# ---------- requests ----------

class StrictModel(BaseModel):
    # Unknown fields are rejected, so a "role" sent in the body gets an error.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class AskFilters(StrictModel):
    file_name: str | None = Field(None, min_length=1, max_length=255, examples=["Refund_Policy.pdf"])
    folder: str | None = Field(None, min_length=1, max_length=1000, examples=["Policies"])
    policy_code: str | None = Field(None, min_length=1, max_length=50, examples=["POL-REF-002"])
    version: str | None = Field(None, min_length=1, max_length=20, examples=["2.0"])


class AskRequest(StrictModel):
    query: str = Field(min_length=1, max_length=1000, examples=["What is our refund policy?"])
    filters: AskFilters | None = Field(None, examples=[None])

    @field_validator("query")
    @classmethod
    def has_words(cls, value: str) -> str:
        if not any(character.isalnum() for character in value):
            raise ValueError("The question must contain at least one letter or number")
        return value


# ---------- wiring ----------

@dataclass
class Services:
    api_keys: ApiKeys
    sync: SyncService
    answers: AnswerService
    store: Store


def build_services(
    settings: Settings, connector: Connector | None = None, embedder: Embedder | None = None,
    llm: LLM | None = None, today: Callable[[], date] = date.today,
) -> Services:
    """Creates every part and connects them. Tests pass in replacements."""
    policy = AccessPolicy.load(settings.access_config)
    api_keys = ApiKeys(settings.api_keys.get_secret_value(), policy)

    if connector is None:
        if settings.connector == "gdrive":
            from app.connectors.gdrive import GoogleDriveConnector

            connector = GoogleDriveConnector(settings.gdrive_folder_id, settings.google_service_account_file)
        else:
            from app.connectors.local import LocalConnector

            connector = LocalConnector(settings.local_folder)
    if embedder is None:
        from app.embedding.sentence_transformer import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(settings.embedding_model)
    if llm is None:
        from app.llm.gemini import GeminiLLM

        key = settings.gemini_api_key
        llm = GeminiLLM(settings.llm_model, settings.llm_thinking, key.get_secret_value() if key else None)

    database = Database(settings.data_dir / "rag.sqlite3")
    # The database ID in the name stops an old index from being used with a new database.
    index_path = settings.data_dir / f"vectors-{database.get_meta('database_id')}.faiss"
    store = Store(database, FaissVectorStore(index_path, embedder.dimension))
    # Apply the current access config at once, without waiting for a sync.
    for document in database.documents():
        level = policy.level_for(document.path)
        if level != document.access_level:
            store.update_location(document.doc_id, document.file_name, document.folder_path, level)

    archive_folders = tuple(name.strip() for name in settings.archive_folders.split(",") if name.strip())
    retriever = Retriever(store, embedder, today, settings.candidates, settings.top_k, archive_folders)
    cache = AnswerCache(settings.cache_size)
    chunker = Chunker(embedder.count_tokens, embedder.max_tokens, settings.chunk_words, settings.chunk_overlap_words)
    sync = SyncService(
        connector, store, embedder, chunker, policy, settings.data_dir / "sync.lock",
        settings.max_file_mb, on_change=cache.clear,
    )
    return Services(api_keys, sync, AnswerService(retriever, llm, cache, today), store)


# ---------- access checks ----------

_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_services(request: Request) -> Services:
    return request.app.state.services


def current_role(
    services: Annotated[Services, Depends(get_services)], key: Annotated[str | None, Security(_key_header)]
) -> Role:
    role = services.api_keys.role_for(key) if key else None
    if role is None:
        raise HTTPException(401, "Missing or invalid API key")
    return role


def sync_role(role: Annotated[Role, Depends(current_role)]) -> Role:
    if not role.can_sync:
        raise HTTPException(403, "This API key is not allowed to sync")
    return role


# ---------- endpoints ----------

def create_app(services: Services | None = None) -> FastAPI:
    if services is None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        # These libraries log full request URLs, which can contain IDs.
        for name in ("httpx", "googleapiclient", "google"):
            logging.getLogger(name).setLevel(logging.WARNING)
        services = build_services(Settings())

    app = FastAPI(title="Google Drive RAG", version="1.0.0")
    app.state.services = services

    @app.post("/ask")
    def ask(
        body: AskRequest,
        role: Annotated[Role, Depends(current_role)],
        services: Annotated[Services, Depends(get_services)],
    ) -> Answer:
        filters = Filters(**body.filters.model_dump()) if body.filters else Filters()
        try:
            return services.answers.ask(body.query, role.levels, filters)
        except LLMError as error:
            logger.error("Could not answer: %s", error)
            raise HTTPException(503, f"The language model is unavailable. {error}") from error

    @app.post("/sync-drive", responses={202: {"model": SyncStatus}})
    def sync_drive(
        _: Annotated[Role, Depends(sync_role)],
        services: Annotated[Services, Depends(get_services)],
        response: Response,
        background: bool = False,
    ) -> SyncReport | SyncStatus:
        try:
            if background:
                services.sync.run_in_background()
                response.status_code = 202
                return services.sync.status()
            return services.sync.run()
        except SyncBusy as error:
            raise HTTPException(409, "A sync is already running") from error
        except ConnectorError as error:
            raise HTTPException(502, f"Sync stopped, nothing was changed. {error}") from error

    @app.get("/sync-drive/status")
    def sync_status(
        _: Annotated[Role, Depends(sync_role)], services: Annotated[Services, Depends(get_services)]
    ) -> SyncStatus:
        return services.sync.status()

    @app.get("/health")
    def health(services: Annotated[Services, Depends(get_services)], response: Response) -> dict[str, str]:
        # During a sync the two stores differ for a moment, which is normal.
        healthy = services.sync.status().state == "running" or services.store.is_consistent()
        response.status_code = 200 if healthy else 503
        return {"status": "ok" if healthy else "index out of step, restart to repair"}

    return app
