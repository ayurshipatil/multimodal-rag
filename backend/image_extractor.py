"""PDF image and vector-chart extraction with OCR pre-indexing."""

from __future__ import annotations

import io
import re
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]
from PIL import Image

from backend.models import ContentType, ExtractedImage
from backend.ocr_engine import OCREngine
from utils.logger import get_logger

logger = get_logger(__name__)

_CHART_KEYWORDS_RE = re.compile(
    r"\b(revenue|profit|growth|sales|quarter|q[1-4]|fy\d{2,4}|20\d{2}|percent|%|usd|\$|"
    r"chart|figure|graph|trend|axis|share|margin|total|units|millions?|billions?)\b",
    re.IGNORECASE,
)


def _rect_intersects_any(rect: fitz.Rect, boxes: list[list[float]], iou_thresh: float = 0.4) -> bool:
    for b in boxes:
        t = fitz.Rect(b[0], b[1], b[2], b[3])
        inter = rect & t
        if inter.is_empty:
            continue
        inter_area = inter.get_area()
        rect_area = max(1e-6, rect.get_area())
        t_area = max(1e-6, t.get_area())
        if inter_area / min(rect_area, t_area) >= iou_thresh:
            return True
    return False


def _cluster_vector_drawings(
    page: fitz.Page,
    exclude_boxes: list[list[float]],
    min_width: float = 140.0,
    min_height: float = 100.0,
    min_primitives: int = 12,
) -> list[fitz.Rect]:
    """
    Cluster dense vector drawing primitives (like Matplotlib/ReportLab vector charts)
    that lie outside detected table regions.
    """
    drawings = page.get_drawings()
    if len(drawings) < min_primitives:
        return []

    rects: list[fitz.Rect] = []
    page_area = max(1.0, page.rect.get_area())
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        fr = fitz.Rect(r)
        # Skip full-page borders/backgrounds
        if fr.get_area() > 0.85 * page_area:
            continue
        if fr.width < 2 and fr.height < 2:
            continue
        if _rect_intersects_any(fr, exclude_boxes, iou_thresh=0.6):
            continue
        rects.append(fr)

    if len(rects) < min_primitives:
        return []

    # Connected-component clustering with a small proximity margin (18 pt)
    margin = 18.0
    clusters: list[tuple[fitz.Rect, int]] = []
    for fr in rects:
        expanded = fitz.Rect(fr.x0 - margin, fr.y0 - margin, fr.x1 + margin, fr.y1 + margin)
        merged_idx = None
        for idx, (c_rect, count) in enumerate(clusters):
            if c_rect.intersects(expanded):
                clusters[idx] = (c_rect | fr, count + 1)
                merged_idx = idx
                break
        if merged_idx is None:
            clusters.append((fr, 1))

    # Second pass to merge overlapping clusters
    merged: list[tuple[fitz.Rect, int]] = []
    for c_rect, count in clusters:
        exp = fitz.Rect(c_rect.x0 - margin, c_rect.y0 - margin, c_rect.x1 + margin, c_rect.y1 + margin)
        did_merge = False
        for idx, (m_rect, m_count) in enumerate(merged):
            if m_rect.intersects(exp):
                merged[idx] = (m_rect | c_rect, m_count + count)
                did_merge = True
                break
        if not did_merge:
            merged.append((c_rect, count))

    results: list[fitz.Rect] = []
    for c_rect, count in merged:
        if count < min_primitives:
            continue
        if c_rect.width < min_width or c_rect.height < min_height:
            continue
        if _rect_intersects_any(c_rect, exclude_boxes, iou_thresh=0.45):
            continue
        # Pad slightly to capture axis labels / titles drawn just outside bars/lines
        padded = fitz.Rect(
            max(page.rect.x0, c_rect.x0 - 30),
            max(page.rect.y0, c_rect.y0 - 26),
            min(page.rect.x1, c_rect.x1 + 20),
            min(page.rect.y1, c_rect.y1 + 26),
        )
        results.append(padded)

    return results


class ImageExtractor:
    """Extracts raster images and vector chart regions from PDF pages."""

    def __init__(
        self,
        output_base_dir: str | Path,
        ocr_engine: OCREngine | None = None,
        min_width: int = 80,
        min_height: int = 80,
    ) -> None:
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        self.ocr_engine = ocr_engine or OCREngine()
        self.min_width = min_width
        self.min_height = min_height

    def extract_images(
        self,
        pdf_path: str | Path,
        doc_id: str,
        doc_name: str,
        table_bboxes_by_page: dict[int, list[list[float]]] | None = None,
        scanned_pages: list[int] | None = None,
    ) -> list[ExtractedImage]:
        """Extract raster images and vector-rendered chart figures from a PDF."""
        path = Path(pdf_path)
        doc_img_dir = self.output_base_dir / doc_id
        doc_img_dir.mkdir(parents=True, exist_ok=True)
        table_bboxes_by_page = table_bboxes_by_page or {}
        scanned_set = set(scanned_pages or [])

        extracted: list[ExtractedImage] = []

        with fitz.open(path) as doc:
            for page_idx in range(doc.page_count):
                page_number = page_idx + 1
                page = doc[page_idx]
                img_counter = 0
                seen_xrefs: set[int] = set()
                raster_rects: list[list[float]] = []

                # 1. Embedded raster images
                for img_info in page.get_images(full=True):
                    xref = img_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)

                    try:
                        base_img = doc.extract_image(xref)
                    except Exception:
                        continue

                    img_bytes = base_img.get("image")
                    if not img_bytes:
                        continue

                    width = int(base_img.get("width", 0))
                    height = int(base_img.get("height", 0))
                    if width < self.min_width or height < self.min_height:
                        continue

                    # Skip extreme banner/divider strips
                    aspect = max(width, height) / max(1, min(width, height))
                    if aspect > 12.0:
                        continue

                    # Check page bounding box if available
                    img_rects = page.get_image_rects(xref)
                    bbox = (
                        [float(img_rects[0].x0), float(img_rects[0].y0), float(img_rects[0].x1), float(img_rects[0].y1)]
                        if img_rects
                        else None
                    )
                    if bbox:
                        raster_rects.append(bbox)
                        # If entire page is a full-page scan already OCR'd into text, skip duplicating the whole page as an image unless it's small enough to be a figure
                        if page_number in scanned_set:
                            page_area = max(1.0, page.rect.get_area())
                            img_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                            if img_area > 0.50 * page_area:
                                continue

                    # Normalize to PNG for broad Vision API & browser compatibility
                    out_path = doc_img_dir / f"page_{page_number}_img_{img_counter}.png"
                    try:
                        with Image.open(io.BytesIO(img_bytes)) as pil_img:
                            pil_img.convert("RGB").save(out_path, format="PNG")
                            width, height = pil_img.size
                    except Exception:
                        out_path.write_bytes(img_bytes)

                    ocr_text = self.ocr_engine.extract_text_from_image(out_path)
                    is_chart = self._looks_like_chart(ocr_text, width, height, is_vector=False)
                    image_id = f"{doc_id}_p{page_number}_img_{img_counter}"

                    extracted.append(
                        ExtractedImage(
                            image_id=image_id,
                            doc_id=doc_id,
                            doc_name=doc_name,
                            page_number=page_number,
                            image_index=img_counter,
                            image_path=str(out_path),
                            width=width,
                            height=height,
                            is_chart_candidate=is_chart,
                            ocr_text=ocr_text,
                            content_type=ContentType.CHART if is_chart else ContentType.IMAGE,
                            bbox=bbox,
                        )
                    )
                    img_counter += 1

                # 2. Vector chart/diagram regions (if not a scanned page)
                if page_number not in scanned_set:
                    exclude = list(table_bboxes_by_page.get(page_number, [])) + raster_rects
                    vector_rects = _cluster_vector_drawings(page, exclude_boxes=exclude)
                    for v_rect in vector_rects:
                        pix = page.get_pixmap(clip=v_rect, dpi=200)
                        if pix.width < self.min_width or pix.height < self.min_height:
                            continue

                        out_path = doc_img_dir / f"page_{page_number}_img_{img_counter}.png"
                        pix.save(str(out_path))
                        ocr_text = self.ocr_engine.extract_text_from_image(out_path)

                        image_id = f"{doc_id}_p{page_number}_img_{img_counter}"
                        extracted.append(
                            ExtractedImage(
                                image_id=image_id,
                                doc_id=doc_id,
                                doc_name=doc_name,
                                page_number=page_number,
                                image_index=img_counter,
                                image_path=str(out_path),
                                width=pix.width,
                                height=pix.height,
                                is_chart_candidate=True,
                                ocr_text=ocr_text,
                                content_type=ContentType.CHART,
                                bbox=[float(v_rect.x0), float(v_rect.y0), float(v_rect.x1), float(v_rect.y1)],
                            )
                        )
                        img_counter += 1

        logger.info("Extracted %d images/charts from %s", len(extracted), doc_name)
        return extracted

    def _looks_like_chart(self, ocr_text: str, width: int, height: int, is_vector: bool) -> bool:
        if is_vector:
            return True
        if not ocr_text:
            return False
        keyword_hits = len(_CHART_KEYWORDS_RE.findall(ocr_text))
        numeric_hits = len(re.findall(r"\b\d+(?:\.\d+)?%?\b", ocr_text))
        return keyword_hits >= 2 or (keyword_hits >= 1 and numeric_hits >= 3)
