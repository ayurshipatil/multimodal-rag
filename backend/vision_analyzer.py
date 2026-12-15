"""Vision-based chart, graph, and image understanding with modular VLM providers."""

from __future__ import annotations

import base64
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from backend.models import ContentType, ExtractedImage
from utils.config import Settings
from utils.logger import get_logger

logger = get_logger(__name__)

_VISION_PROMPT = """Analyze this image extracted from page {page_number} of "{doc_name}".
OCR text detected inside the image (may be partial): {ocr_hint}

Provide a JSON object with these exact keys:
- "content_category": either "chart" (for bar/line/pie/scatter/area charts, graphs, plots, financial diagrams) or "image" (for photos, logos, schematics, illustrations).
- "chart_type": specific type such as "bar chart", "line chart", "pie chart", "grouped bar chart", "scatter plot", "diagram", "table screenshot", or "photograph".
- "description": a detailed, factual description capturing the title, x-axis and y-axis labels, units, legends, trends, comparisons, and ALL visible numerical values/percentages exactly as shown. Do not invent numbers that are not clearly visible.

Return valid JSON only."""


@dataclass
class VisionAnalysisResult:
    content_category: str
    chart_type: str
    description: str
    model_name: str
    status: str


def _parse_vlm_json(raw_text: str, default_category: str, model_name: str) -> VisionAnalysisResult:
    """Parse structured JSON from VLM output, falling back gracefully to raw text."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        data = json.loads(cleaned)
        cat = str(data.get("content_category", default_category)).strip().lower()
        if cat not in {"chart", "image"}:
            cat = default_category
        chart_type = str(data.get("chart_type", "unknown")).strip() or "unknown"
        desc = str(data.get("description", "")).strip() or raw_text.strip()
        return VisionAnalysisResult(
            content_category=cat,
            chart_type=chart_type,
            description=desc,
            model_name=model_name,
            status="analyzed",
        )
    except Exception:
        return VisionAnalysisResult(
            content_category=default_category,
            chart_type="chart" if default_category == "chart" else "image",
            description=raw_text.strip(),
            model_name=model_name,
            status="analyzed",
        )


class BaseVisionProvider(ABC):
    """Abstract interface for vision-capable image/chart understanding models."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier for this provider."""

    @abstractmethod
    def analyze_image(
        self,
        image_path: Path,
        ocr_text: str,
        page_number: int,
        doc_name: str,
        is_chart_candidate: bool,
    ) -> VisionAnalysisResult:
        """Analyze an extracted image or chart and return structured descriptions."""


class OpenAIVisionProvider(BaseVisionProvider):
    """Uses OpenAI Vision models (e.g., gpt-4o-mini / gpt-4o)."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    @property
    def provider_name(self) -> str:
        return f"openai:{self.model}"

    def analyze_image(
        self,
        image_path: Path,
        ocr_text: str,
        page_number: int,
        doc_name: str,
        is_chart_candidate: bool,
    ) -> VisionAnalysisResult:
        b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        prompt = _VISION_PROMPT.format(
            page_number=page_number,
            doc_name=doc_name,
            ocr_hint=ocr_text[:1000] if ocr_text else "None",
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            max_tokens=700,
            temperature=0.1,
        )
        text = resp.choices[0].message.content or ""
        default_cat = "chart" if is_chart_candidate else "image"
        return _parse_vlm_json(text, default_cat, self.provider_name)


class GeminiVisionProvider(BaseVisionProvider):
    """Uses Google Gemini multimodal vision models."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    @property
    def provider_name(self) -> str:
        return f"gemini:{self.model}"

    def analyze_image(
        self,
        image_path: Path,
        ocr_text: str,
        page_number: int,
        doc_name: str,
        is_chart_candidate: bool,
    ) -> VisionAnalysisResult:
        prompt = _VISION_PROMPT.format(
            page_number=page_number,
            doc_name=doc_name,
            ocr_hint=ocr_text[:1000] if ocr_text else "None",
        )
        with Image.open(image_path) as img:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=[prompt, img],
            )
        text = getattr(resp, "text", "") or ""
        default_cat = "chart" if is_chart_candidate else "image"
        return _parse_vlm_json(text, default_cat, self.provider_name)


class OllamaVisionProvider(BaseVisionProvider):
    """Uses a local Ollama vision model (e.g., llava, llama3.2-vision)."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llava") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def provider_name(self) -> str:
        return f"ollama:{self.model}"

    def analyze_image(
        self,
        image_path: Path,
        ocr_text: str,
        page_number: int,
        doc_name: str,
        is_chart_candidate: bool,
    ) -> VisionAnalysisResult:
        b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        prompt = _VISION_PROMPT.format(
            page_number=page_number,
            doc_name=doc_name,
            ocr_hint=ocr_text[:1000] if ocr_text else "None",
        )
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt, "images": [b64]}],
                "stream": False,
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        text = resp.json().get("message", {}).get("content", "")
        default_cat = "chart" if is_chart_candidate else "image"
        return _parse_vlm_json(text, default_cat, self.provider_name)


class LocalOCRCVFallbackProvider(BaseVisionProvider):
    """
    Deterministic local CV + OCR analyzer used when no VLM API key or Ollama server is configured.
    Extracts factual visual statistics (dimensions, edge/line structure, OCR labels and numbers)
    without inventing semantic interpretations.
    """

    @property
    def provider_name(self) -> str:
        return "local-ocr-cv-fallback"

    def analyze_image(
        self,
        image_path: Path,
        ocr_text: str,
        page_number: int,
        doc_name: str,
        is_chart_candidate: bool,
    ) -> VisionAnalysisResult:
        img = cv2.imread(str(image_path))
        height, width = img.shape[:2] if img is not None else (0, 0)
        chart_type = "diagram or figure"
        visual_notes: list[str] = []

        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.mean(edges > 0))
            white_ratio = float(np.mean(gray > 240))

            # Detect horizontal/vertical grid/axis lines
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=40, maxLineGap=8)
            horiz = 0
            vert = 0
            if lines is not None:
                for line in lines.reshape(-1, 4):
                    dx = abs(int(line[2]) - int(line[0]))
                    dy = abs(int(line[3]) - int(line[1]))
                    if dx > 3 * max(1, dy):
                        horiz += 1
                    elif dy > 3 * max(1, dx):
                        vert += 1

            # Detect circular shapes (potential pie chart) only if no strong XY axis grid is present
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60, param1=100, param2=75, minRadius=40, maxRadius=280
            )
            if horiz >= 3 and vert >= 2:
                chart_type = "bar/line chart candidate"
            elif circles is not None and white_ratio > 0.35 and horiz < 3:
                chart_type = "circular/pie chart candidate"
            elif is_chart_candidate:
                chart_type = "chart or structured diagram"
            elif white_ratio < 0.25 and edge_density > 0.04:
                chart_type = "photographic or raster image"

            visual_notes.append(
                f"Resolution {width}x{height}px, background lightness {white_ratio:.0%}, "
                f"detected {horiz} horizontal and {vert} vertical structural lines."
            )

        clean_ocr = " | ".join(line.strip() for line in ocr_text.splitlines() if line.strip())
        nums = re.findall(r"[$€£¥]?\d[\d,]*(?:\.\d+)?%?", clean_ocr)

        desc_parts = [
            f"Visual figure from {doc_name} (Page {page_number}), classified as {chart_type}.",
        ]
        if visual_notes:
            desc_parts.append(" ".join(visual_notes))
        if clean_ocr:
            desc_parts.append(f"OCR-extracted labels and text: {clean_ocr}.")
        else:
            desc_parts.append("No text labels detected by local OCR.")
        if nums:
            desc_parts.append(f"Numeric values detected inside figure: {', '.join(nums[:20])}.")
        desc_parts.append(
            "[Note: Analyzed with local OCR+CV fallback; configure OPENAI_API_KEY, GEMINI_API_KEY, "
            "or Ollama for full Vision-LLM interpretation.]"
        )

        is_chart = is_chart_candidate or "chart" in chart_type
        return VisionAnalysisResult(
            content_category="chart" if is_chart else "image",
            chart_type=chart_type,
            description=" ".join(desc_parts),
            model_name=self.provider_name,
            status="fallback_no_vlm_key",
        )


class VisionAnalyzer:
    """Orchestrates provider selection and chart/image analysis with resilient fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.fallback = LocalOCRCVFallbackProvider()
        self.provider: BaseVisionProvider = self._build_provider(settings)

    def _ollama_reachable(self) -> bool:
        try:
            r = httpx.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def _build_provider(self, settings: Settings) -> BaseVisionProvider:
        pref = settings.vision_provider
        if pref == "openai" and settings.openai_api_key:
            return OpenAIVisionProvider(settings.openai_api_key, settings.openai_vision_model)
        if pref == "gemini" and settings.gemini_api_key:
            return GeminiVisionProvider(settings.gemini_api_key, settings.gemini_vision_model)
        if pref == "ollama" and self._ollama_reachable():
            return OllamaVisionProvider(settings.ollama_base_url, settings.ollama_vision_model)
        if pref == "local_ocr":
            return self.fallback

        # Auto resolution
        if pref == "auto":
            if settings.openai_api_key:
                return OpenAIVisionProvider(settings.openai_api_key, settings.openai_vision_model)
            if settings.gemini_api_key:
                return GeminiVisionProvider(settings.gemini_api_key, settings.gemini_vision_model)
            if self._ollama_reachable():
                return OllamaVisionProvider(settings.ollama_base_url, settings.ollama_vision_model)

        logger.info("No VLM API key/server configured; using local OCR+CV fallback for vision analysis.")
        return self.fallback

    def analyze_images(self, images: list[ExtractedImage]) -> list[ExtractedImage]:
        """Analyze a list of extracted images and populate descriptions & metadata in-place."""
        for img in images:
            path = Path(img.image_path)
            if not path.exists():
                img.vision_status = "missing_file"
                continue
            try:
                res = self.provider.analyze_image(
                    image_path=path,
                    ocr_text=img.ocr_text,
                    page_number=img.page_number,
                    doc_name=img.doc_name,
                    is_chart_candidate=img.is_chart_candidate,
                )
            except Exception as exc:
                logger.warning(
                    "Primary vision provider %s failed for %s (%s); falling back to local OCR+CV.",
                    self.provider.provider_name,
                    img.image_id,
                    exc,
                )
                res = self.fallback.analyze_image(
                    image_path=path,
                    ocr_text=img.ocr_text,
                    page_number=img.page_number,
                    doc_name=img.doc_name,
                    is_chart_candidate=img.is_chart_candidate,
                )
                res.status = f"fallback_after_error: {type(exc).__name__}"

            img.content_type = ContentType.CHART if res.content_category == "chart" else ContentType.IMAGE
            img.chart_type = res.chart_type
            img.description = res.description
            img.vision_model = res.model_name
            img.vision_status = res.status

        return images
