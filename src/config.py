import atexit
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

_QDRANT_CLIENT_CACHE: dict[str, "QdrantClient"] = {}
_QDRANT_CACHE_LOCK = threading.Lock()


class Settings(BaseSettings):
    """Application settings loaded from environment and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    qdrant_url: str | None = None
    qdrant_local_path: Path = Path("./qdrant_storage")
    qdrant_collection: str = "tech_datasheets"
    graph_store_path: Path = Path("./data/graphs/knowledge_graph.graphml")
    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    sparse_model_name: str = "Qdrant/bm25"
    reranker_model_name: str = "BAAI/bge-reranker-base"

    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    raw_pdf_dir: Path = Path("./data/raw_pdfs")
    processed_dir: Path = Path("./data/processed")
    graphs_dir: Path = Path("./data/graphs")

    llm_provider: str = "ollama"
    llm_model: str = "qwen3.5:4b"
    openai_api_key: str = "ollama"
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen3.5:4b"
    openai_base_url: str = "http://localhost:11434/v1"
    extractor_concurrency: int | None = None
    extractor_delay_sec: float | None = None

    @field_validator("qdrant_url", mode="before")
    @classmethod
    def empty_qdrant_url_to_none(cls, value: str | None) -> str | None:
        """Treat empty or whitespace-only QDRANT_URL values as None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def ensure_data_dirs(self) -> "Settings":
        """Create configured data directories if they do not exist."""
        self.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.graph_store_path.parent.mkdir(parents=True, exist_ok=True)
        return self

    def get_qdrant_client(self) -> "QdrantClient":
        """Return a cached remote or local QdrantClient to prevent storage lock collisions."""
        from qdrant_client import QdrantClient

        with _QDRANT_CACHE_LOCK:
            if self.qdrant_url:
                cache_key = f"url:{self.qdrant_url}"
                if cache_key not in _QDRANT_CLIENT_CACHE:
                    _QDRANT_CLIENT_CACHE[cache_key] = QdrantClient(url=self.qdrant_url)
                return _QDRANT_CLIENT_CACHE[cache_key]

            self.qdrant_local_path.mkdir(parents=True, exist_ok=True)
            resolved_path = str(self.qdrant_local_path.resolve())
            cache_key = f"path:{resolved_path}"
            if cache_key not in _QDRANT_CLIENT_CACHE:
                local_client = QdrantClient(path=resolved_path)
                atexit.register(local_client.close)
                _QDRANT_CLIENT_CACHE[cache_key] = local_client
            return _QDRANT_CLIENT_CACHE[cache_key]


settings = Settings()
