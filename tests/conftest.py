"""Shared pytest fixtures for isolated test execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils.config import PROJECT_ROOT, Settings
from utils.sample_data import generate_sample_pdfs


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings writing all artifacts to pytest's tmp_path while reusing local ONNX cache."""
    settings = Settings(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        extracted_images_dir=tmp_path / "data" / "extracted_images",
        processed_dir=tmp_path / "data" / "processed",
        samples_dir=tmp_path / "data" / "samples",
        vector_db_dir=tmp_path / "vector_db",
        onnx_cache_dir=PROJECT_ROOT / "vector_db" / "onnx_models",
        logs_dir=tmp_path / "logs",
        llm_provider="extractive",
        vision_provider="local_ocr",
        embedding_provider="local",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture(scope="session")
def sample_pdf_paths(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Generate sample PDFs once per test session."""
    out_dir = tmp_path_factory.mktemp("sample_pdfs")
    return generate_sample_pdfs(out_dir)
