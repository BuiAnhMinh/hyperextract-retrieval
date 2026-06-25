from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import quote

from dotenv import load_dotenv


load_dotenv()


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _database_url_from_env() -> str | None:
    explicit = os.getenv("DATABASE_URL")
    if explicit:
        return explicit

    host = os.getenv("DB_HOST")
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    name = os.getenv("DB_NAME")
    if not all([host, user, password, name]):
        return None

    port = os.getenv("DB_PORT", "5432")
    return (
        f"postgres://{quote(user or '')}:{quote(password or '')}"
        f"@{host}:{port}/{quote(name or '')}"
    )


def require_database_url(database_url: str | None) -> str:
    if database_url:
        return database_url
    raise RuntimeError(
        "DATABASE_URL is required. Create a .env file from .env.example and set "
        "DATABASE_URL=postgres://user:password@host:port/database, or set "
        "DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, and DB_NAME."
    )


@dataclass(frozen=True)
class Settings:
    database_url: str | None = _database_url_from_env()
    read_only_db: bool = _bool("INDEX_READ_ONLY_DB", True)
    pool_concurrency: int = int(os.getenv("DB_POOL_CONCURRENCY", "10"))

    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "local").lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "auto")
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "8"))
    embedding_max_length: int = int(os.getenv("EMBEDDING_MAX_LENGTH", "768"))
    hf_local_files_only: bool = _bool("HF_LOCAL_FILES_ONLY", False)
    embedding_url: str | None = os.getenv("EMBEDDING_URL")
    request_timeout: float = float(os.getenv("MODEL_REQUEST_TIMEOUT", "120"))

    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
    query_expansion_enabled: bool = _bool("QUERY_EXPANSION_ENABLED", False)
    llm_model: str = os.getenv("LLM_MODEL", "google/gemini-2.5-flash-lite")
    tokenizer: str = os.getenv("TOKENIZER", "underthesea").lower()
    tokenize_add_unaccented: bool = _bool("TOKENIZE_ADD_UNACCENTED", True)
    tokenize_remove_stopwords: bool = _bool("TOKENIZE_REMOVE_STOPWORDS", False)

    top_k: int = int(os.getenv("TOP_K", "20"))
    lexical_backend: str = os.getenv("LEXICAL_BACKEND", "tantivy").lower()
    tantivy_index_path: str = os.getenv("TANTIVY_INDEX_PATH", "data/tantivy/retrieval")
    tantivy_heap_size: int = int(os.getenv("TANTIVY_HEAP_SIZE", "268435456"))
    tantivy_search_limit: int = int(os.getenv("TANTIVY_SEARCH_LIMIT", "2000"))
    tantivy_hybrid_alpha: float = float(os.getenv("TANTIVY_HYBRID_ALPHA", "0.12"))
    bm25_top: int = int(os.getenv("BM25_TOP", "300"))
    dense_top: int = int(os.getenv("DENSE_TOP", "500"))
    dense_search_mode: str = os.getenv("DENSE_SEARCH_MODE", "ann").lower()
    hnsw_ef_search: int = int(os.getenv("HNSW_EF_SEARCH", "100"))
    rerank_candidates: int = int(os.getenv("RERANK_CANDIDATES", "80"))
    hybrid_alpha: float = float(os.getenv("HYBRID_ALPHA", "0.18"))
    both_seen_bonus: float = float(os.getenv("BOTH_SEEN_BONUS", "0.20"))
    document_number_filter_enabled: bool = _bool("DOCUMENT_NUMBER_FILTER_ENABLED", True)
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "4000"))
    chunk_min_chars: int = int(os.getenv("CHUNK_MIN_CHARS", "200"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "200"))


def get_settings() -> Settings:
    return Settings()
