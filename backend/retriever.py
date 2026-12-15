"""Hybrid semantic + modality-aware retriever over ChromaDB multimodal records."""

from __future__ import annotations

import re
from typing import Iterable

from backend.models import ContentType, ExtractedImage, ExtractedTable, ProcessedDocument, RetrievedContext
from backend.vector_store import MultimodalVectorStore

_VISUAL_QUERY_RE = re.compile(
    r"\b(chart|graph|plot|figure|diagram|visual|pie|bar|line|trend|share|distribution|image)\b",
    re.IGNORECASE,
)
_NUMERIC_QUERY_RE = re.compile(
    r"\b(revenue|profit|cost|margin|table|highest|lowest|compare|comparison|percentage|percent|"
    r"increase|decrease|growth|total|sum|average|mean|orders|gmv|value|debt|cash)\b",
    re.IGNORECASE,
)


def _tokenize_alnum(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) >= 2}


class MultimodalRetriever:
    """Retrieves and re-ranks relevant text, table, and chart/image contexts."""

    def __init__(self, vector_store: MultimodalVectorStore) -> None:
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        doc_ids: list[str] | None = None,
        content_types: list[str] | None = None,
        text_only_mode: bool = False,
    ) -> list[RetrievedContext]:
        """Retrieve top-k contexts using vector similarity + lexical/modality re-ranking."""
        fetch_k = max(top_k * 2, 10)
        candidates = self.vector_store.query(
            query_text=query,
            top_k=fetch_k,
            doc_ids=doc_ids,
            content_types=content_types,
            text_only_mode=text_only_mode,
        )
        if not candidates or text_only_mode:
            return candidates[:top_k]

        q_tokens = _tokenize_alnum(query)
        wants_visual = bool(_VISUAL_QUERY_RE.search(query))
        wants_numeric = bool(_NUMERIC_QUERY_RE.search(query))

        reranked: list[tuple[float, RetrievedContext]] = []
        for ctx in candidates:
            c_tokens = _tokenize_alnum(ctx.content)
            overlap_ratio = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            boost = 0.15 * overlap_ratio
            if wants_visual and ctx.content_type in {ContentType.CHART, ContentType.IMAGE}:
                boost += 0.08
            if wants_numeric and ctx.content_type == ContentType.TABLE:
                boost += 0.08

            combined_score = min(1.0, round(ctx.score + boost, 4))
            updated = ctx.model_copy(update={"score": combined_score})
            reranked.append((combined_score, updated))

        reranked.sort(key=lambda pair: pair[0], reverse=True)
        return [ctx for _, ctx in reranked[:top_k]]

    @staticmethod
    def resolve_tables_for_contexts(
        contexts: Iterable[RetrievedContext],
        processed_docs_by_id: dict[str, ProcessedDocument],
    ) -> list[ExtractedTable]:
        """Collect unique ExtractedTable objects referenced by retrieved contexts (plus doc tables if needed)."""
        seen_ids: set[str] = set()
        tables: list[ExtractedTable] = []

        for ctx in contexts:
            if ctx.content_type != ContentType.TABLE:
                continue
            table_id = str(ctx.metadata.get("table_id") or "")
            doc = processed_docs_by_id.get(ctx.doc_id)
            if not doc:
                continue
            for tbl in doc.tables:
                if tbl.table_id == table_id and tbl.table_id not in seen_ids:
                    seen_ids.add(tbl.table_id)
                    tables.append(tbl)

        # Fallback: if no table was directly in top-k, include tables on retrieved pages
        if not tables:
            for ctx in contexts:
                doc = processed_docs_by_id.get(ctx.doc_id)
                if not doc:
                    continue
                for tbl in doc.tables:
                    if tbl.page_number == ctx.page_number and tbl.table_id not in seen_ids:
                        seen_ids.add(tbl.table_id)
                        tables.append(tbl)

        return tables

    @staticmethod
    def resolve_images_for_contexts(
        contexts: Iterable[RetrievedContext],
        processed_docs_by_id: dict[str, ProcessedDocument],
    ) -> dict[str, ExtractedImage]:
        """Map image_id -> ExtractedImage for retrieved chart/image contexts."""
        image_map: dict[str, ExtractedImage] = {}
        for ctx in contexts:
            if ctx.content_type not in {ContentType.CHART, ContentType.IMAGE}:
                continue
            image_id = str(ctx.metadata.get("image_id") or "")
            doc = processed_docs_by_id.get(ctx.doc_id)
            if not doc:
                continue
            for img in doc.images:
                if img.image_id == image_id:
                    image_map[image_id] = img
        return image_map
