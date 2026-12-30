"""All settings, read from environment variables or the .env file."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    # Where documents come from
    connector: Literal["gdrive", "local"] = "local"
    local_folder: Path = Path("sample_data/drive_upload")
    gdrive_folder_id: str = ""
    google_service_account_file: Path = Path("service-account.json")
    max_file_mb: int = 50

    # Where the index is stored
    data_dir: Path = Path("data")

    # Security: "key:role,key:role"
    api_keys: SecretStr = SecretStr("")
    access_config: Path = Path("config/access.yaml")

    # Embedding and chunking
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_words: int = 200
    chunk_overlap_words: int = 30

    # Retrieval
    candidates: int = 30
    top_k: int = 8
    archive_folders: str = "archive"

    # LLM
    gemini_api_key: SecretStr | None = None
    llm_model: str = "gemini-3.5-flash-lite"
    llm_thinking: Literal["low", "medium", "high"] = "medium"

    cache_size: int = 256
