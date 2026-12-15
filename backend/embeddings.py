"""Modular embedding providers (Local ONNX MiniLM, OpenAI, Google Gemini)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from utils.config import Settings
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseEmbeddingProvider(ABC):
    """Abstract interface for text and multimodal-description embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable identifier for the embedding backend."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Expected embedding vector dimensionality."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate vector embeddings for a batch of documents."""

    def embed_query(self, text: str) -> list[float]:
        """Generate a vector embedding for a single search query."""
        vectors = self.embed_documents([text])
        return vectors[0] if vectors else []


class LocalONNXEmbeddingProvider(BaseEmbeddingProvider):
    """Local neural sentence embeddings using all-MiniLM-L6-v2 via ONNX Runtime (384-d)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_dir: Path | None = None) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        if cache_dir is not None:
            model_cache = Path(cache_dir) / model_name
            model_cache.mkdir(parents=True, exist_ok=True)
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = model_cache
            self._ensure_model_downloaded(ONNXMiniLM_L6_V2, model_cache)

        self._model_name = model_name
        self._ef = ONNXMiniLM_L6_V2()

    @staticmethod
    def _ensure_model_downloaded(cls_ref: type, model_cache: Path) -> None:
        """Download ONNX model archive with a generous timeout to avoid Chroma's 5s default ReadTimeout."""
        extracted_dir = model_cache / cls_ref.EXTRACTED_FOLDER_NAME
        archive_path = model_cache / cls_ref.ARCHIVE_FILENAME
        if (extracted_dir / "model.onnx").exists():
            return

        import tarfile
        import httpx

        logger.info("Downloading local ONNX MiniLM weights to %s ...", model_cache)
        with httpx.stream("GET", cls_ref.MODEL_DOWNLOAD_URL, timeout=120.0, follow_redirects=True) as resp:
            resp.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    f.write(chunk)

        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=model_cache)
        logger.info("Local ONNX MiniLM weights ready.")

    @property
    def provider_name(self) -> str:
        return f"local-onnx:{self._model_name}"

    @property
    def dimension(self) -> int:
        return 384

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        clean_texts = [t if t and t.strip() else " " for t in texts]
        if not clean_texts:
            return []
        embeddings = self._ef(clean_texts)
        return [[float(x) for x in vec] for vec in embeddings]


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI text embedding provider (e.g., text-embedding-3-small)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    @property
    def provider_name(self) -> str:
        return f"openai:{self.model}"

    @property
    def dimension(self) -> int:
        return 3072 if "large" in self.model else 1536

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        clean_texts = [t if t and t.strip() else " " for t in texts]
        if not clean_texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(clean_texts), batch_size):
            batch = clean_texts[start : start + batch_size]
            resp = self.client.embeddings.create(input=batch, model=self.model)
            vectors.extend([[float(x) for x in item.embedding] for item in resp.data])
        return vectors


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Google Gemini text embedding provider."""

    def __init__(self, api_key: str, model: str = "text-embedding-004") -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    @property
    def provider_name(self) -> str:
        return f"gemini:{self.model}"

    @property
    def dimension(self) -> int:
        return 768

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        clean_texts = [t if t and t.strip() else " " for t in texts]
        if not clean_texts:
            return []
        vectors: list[list[float]] = []
        for text in clean_texts:
            resp = self.client.models.embed_content(model=self.model, contents=text)
            emb = resp.embeddings[0].values
            vectors.append([float(x) for x in emb])
        return vectors


def create_embedding_provider(settings: Settings) -> BaseEmbeddingProvider:
    """Factory that builds the configured embedding provider."""
    pref = settings.embedding_provider
    if pref == "openai" and settings.openai_api_key:
        logger.info("Using OpenAI embedding provider (%s).", settings.openai_embedding_model)
        return OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embedding_model)
    if pref == "gemini" and settings.gemini_api_key:
        logger.info("Using Gemini embedding provider (%s).", settings.gemini_embedding_model)
        return GeminiEmbeddingProvider(settings.gemini_api_key, settings.gemini_embedding_model)
    if pref == "auto":
        # Prefer local ONNX MiniLM when no explicit cloud provider is forced, or OpenAI/Gemini if configured
        if settings.openai_api_key:
            logger.info("Auto-selected OpenAI embedding provider (%s).", settings.openai_embedding_model)
            return OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embedding_model)
        if settings.gemini_api_key:
            logger.info("Auto-selected Gemini embedding provider (%s).", settings.gemini_embedding_model)
            return GeminiEmbeddingProvider(settings.gemini_api_key, settings.gemini_embedding_model)

    logger.info("Using local ONNX MiniLM embedding provider (%s).", settings.local_embedding_model)
    return LocalONNXEmbeddingProvider(
        model_name=settings.local_embedding_model,
        cache_dir=settings.onnx_cache_dir,
    )
