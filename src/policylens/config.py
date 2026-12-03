"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
_ALLOWED_GEMINI_FLASH_LITE_PREFIXES = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
_LEGACY_GEMINI_PREFIXES = (
    "gemini-1.5",
    "gemini-2.0",
    "gemini-2.5",
    "gemini-3.5-flash",
    "gemini-3.7-flash",
)


def resolve_gemini_model(configured_model: str | None) -> str:
    """Resolve configured LLM model to a supported GA Gemini Interactions API v1 model."""
    if configured_model is None:
        return DEFAULT_GEMINI_MODEL
    cleaned = configured_model.strip()
    if not cleaned or cleaned.lower() == "gpt-4o-mini":
        return DEFAULT_GEMINI_MODEL

    unprefixed = cleaned.removeprefix("models/")
    lowered = unprefixed.lower()
    if lowered.startswith(_ALLOWED_GEMINI_FLASH_LITE_PREFIXES):
        return unprefixed
    if lowered.startswith(_LEGACY_GEMINI_PREFIXES):
        return DEFAULT_GEMINI_MODEL
    return unprefixed


class Settings(BaseSettings):
    """Runtime settings for PolicyLens RAG API, storage, retrieval, and UI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application & Ports
    app_env: str = "development"
    app_name: str = "policylens-rag"
    api_host: str = "0.0.0.0"
    api_port: int = 8301
    api_base_url: str = "http://localhost:8301"
    streamlit_port: int = 8501

    # Corpus & Vector Storage
    sample_corpus_dir: Path = Path("data/sample")
    qdrant_path: str = "./qdrant_storage"
    qdrant_url: str | None = None
    qdrant_collection: str = "policylens_chunks"

    # Providers
    embedding_provider: Literal["fastembed", "hash", "local", "openai", "gemini", "ollama"] = (
        "fastembed"
    )
    embedding_dim: int = Field(default=384, ge=64, le=4096)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    llm_provider: Literal["local", "openai", "gemini", "ollama"] = "local"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    gemini_api_key: str | None = None
    llm_timeout_seconds: float = Field(default=20.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    reranker_provider: Literal["local", "jina", "cohere"] = "local"
    reranker_api_key: str | None = None
    reranker_model: str = "jina-reranker-v2-base-multilingual"

    # Ingestion & Retrieval Hyperparameters
    chunk_size: int = Field(default=900, ge=200, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    top_k_dense: int = Field(default=15, ge=1, le=50)
    top_k_sparse: int = Field(default=15, ge=1, le=50)
    top_k_final: int = Field(default=4, ge=1, le=15)
    rrf_k: int = Field(default=60, ge=1, le=200)
    abstention_threshold: float = Field(default=0.34, ge=0.0, le=1.0)
    max_query_chars: int = Field(default=1000, ge=50, le=8000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
