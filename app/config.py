"""
config.py — Centralized application configuration.

Supports both OpenAI and Google Gemini as LLM/embedding providers.
Gemini is recommended for free usage — 1500 requests/day at no cost.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Provider selection ────────────────────────────────────────────────
    # "openai"  → uses OpenAI API (requires credits)
    # "gemini"  → uses Google Gemini API (free tier available)
    llm_provider: str = Field(
        default="openai",
        description="LLM provider: 'openai' or 'gemini'"
    )

    # ── OpenAI ────────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Required if llm_provider=openai."
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model."
    )
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI chat model."
    )

    # ── Google Gemini ─────────────────────────────────────────────────────
    gemini_api_key: str = Field(
        default="",
        description="Google Gemini API key. Required if llm_provider=gemini."
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model."
    )
    gemini_llm_model: str = Field(
        default="gemini-3.6-flash",
        description="Gemini chat model."
    )

    # ── Chunking ──────────────────────────────────────────────────────────
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=150)

    # ── Retrieval ─────────────────────────────────────────────────────────
    top_k: int = Field(default=4)

    # ── Storage ───────────────────────────────────────────────────────────
    vector_store_path: str = Field(default="data/vector_store")

    # ── Vector store backend ──────────────────────────────────────────────
    # "faiss"  → local files (default; lost on Render free-tier restarts)
    # "qdrant" → Qdrant Cloud (free tier; persists across restarts)
    vector_store_provider: str = Field(default="faiss", description="'faiss' or 'qdrant'")
    qdrant_url: str = Field(default="", description="Qdrant Cloud URL, or ':memory:' for tests")
    qdrant_api_key: str = Field(default="")
    qdrant_collection: str = Field(default="rag_chunks")
    upload_dir: str = Field(default="data/uploads")

    # ── API ───────────────────────────────────────────────────────────────
    max_upload_size_mb: int = Field(default=20)
    app_name: str = Field(default="SDE Knowledge RAG Assistant")
    debug: bool = Field(default=False)
    cors_origins: list[str] = Field(default=["*"])


settings = Settings()
