"""Application configuration management using environment variables and Pydantic."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None or not val.strip():
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


class Settings(BaseModel):
    """Centralized configuration for Multimodal RAG."""

    project_root: Path = Field(default=PROJECT_ROOT)
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    uploads_dir: Path = Field(default=PROJECT_ROOT / "data" / "uploads")
    extracted_images_dir: Path = Field(default=PROJECT_ROOT / "data" / "extracted_images")
    processed_dir: Path = Field(default=PROJECT_ROOT / "data" / "processed")
    samples_dir: Path = Field(default=PROJECT_ROOT / "data" / "samples")
    vector_db_dir: Path = Field(default=PROJECT_ROOT / "vector_db")
    onnx_cache_dir: Path = Field(default=PROJECT_ROOT / "vector_db" / "onnx_models")
    logs_dir: Path = Field(default=PROJECT_ROOT / "logs")

    # Provider selection
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower())
    vision_provider: str = Field(default_factory=lambda: os.getenv("VISION_PROVIDER", "auto").strip().lower())
    embedding_provider: str = Field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower())

    # OpenAI
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_chat_model: str = Field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip())
    openai_vision_model: str = Field(default_factory=lambda: os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini").strip())
    openai_embedding_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    )

    # Google Gemini
    gemini_api_key: str = Field(
        default_factory=lambda: (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    )
    gemini_chat_model: str = Field(default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip())
    gemini_vision_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash").strip()
    )
    gemini_embedding_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004").strip()
    )

    # Ollama
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip())
    ollama_chat_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_CHAT_MODEL", "llama3.1").strip())
    ollama_vision_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_VISION_MODEL", "llava").strip())

    # Local embeddings
    local_embedding_model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
    )

    # Limits & processing
    max_file_size_mb: int = Field(default_factory=lambda: _env_int("MAX_FILE_SIZE_MB", 50))
    chunk_size: int = Field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    chunk_overlap: int = Field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 120))
    top_k_results: int = Field(default_factory=lambda: _env_int("TOP_K_RESULTS", 6))
    ocr_enabled: bool = Field(default_factory=lambda: _env_bool("OCR_ENABLED", True))
    min_image_width: int = Field(default_factory=lambda: _env_int("MIN_IMAGE_WIDTH", 80))
    min_image_height: int = Field(default_factory=lambda: _env_int("MIN_IMAGE_HEIGHT", 80))

    api_base_url: str = Field(default_factory=lambda: os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip())
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    def ensure_directories(self) -> None:
        """Create required application directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.extracted_images_dir,
            self.processed_dir,
            self.samples_dir,
            self.vector_db_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def get_sanitized_provider_status(self) -> dict[str, Any]:
        """Return provider availability without exposing secret keys."""
        return {
            "llm_provider": self.llm_provider,
            "vision_provider": self.vision_provider,
            "embedding_provider": self.embedding_provider,
            "openai_configured": bool(self.openai_api_key),
            "gemini_configured": bool(self.gemini_api_key),
            "ollama_base_url": self.ollama_base_url,
            "local_embedding_model": self.local_embedding_model,
            "ocr_enabled": self.ocr_enabled,
        }


def get_settings() -> Settings:
    """Load fresh settings and ensure workspace directories exist."""
    settings = Settings()
    settings.ensure_directories()
    return settings
