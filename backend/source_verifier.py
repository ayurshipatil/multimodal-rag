"""Source citation builder and numerical grounding verifier."""

from __future__ import annotations

import re
from typing import Any

from backend.models import (
    ContentType,
    ExtractedImage,
    ExtractedTable,
    RetrievedContext,
    SourceCitation,
)

_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?%?\b")


class SourceVerifier:
    """Constructs structured source citations and checks numerical grounding against retrieved evidence."""

    def build_citations(
        self,
        contexts: list[RetrievedContext],
        tables_by_id: dict[str, ExtractedTable],
        images_by_id: dict[str, ExtractedImage],
    ) -> list[SourceCitation]:
        citations: list[SourceCitation] = []
        seen_keys: set[tuple[str, int, str, str]] = set()

        for ctx in contexts:
            table_id = str(ctx.metadata.get("table_id") or "")
            image_id = str(ctx.metadata.get("image_id") or "")
            dedup_key = (ctx.doc_id, ctx.page_number, ctx.content_type.value, table_id or image_id or ctx.chunk_id)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            tbl = tables_by_id.get(table_id) if table_id else None
            img = images_by_id.get(image_id) if image_id else None

            snippet = ctx.content[:450] + ("..." if len(ctx.content) > 450 else "")
            citations.append(
                SourceCitation(
                    doc_id=ctx.doc_id,
                    doc_name=ctx.doc_name,
                    page_number=ctx.page_number,
                    content_type=ctx.content_type,
                    snippet=snippet,
                    score=ctx.score,
                    table_id=tbl.table_id if tbl else (table_id or None),
                    table_markdown=tbl.markdown if tbl else None,
                    table_csv=tbl.csv if tbl else None,
                    image_id=img.image_id if img else (image_id or None),
                    image_path=img.image_path if img else ctx.metadata.get("image_path"),
                    vision_model=img.vision_model if img else ctx.metadata.get("vision_model"),
                )
            )

        return citations

    def verify_numerical_grounding(
        self,
        answer: str,
        contexts: list[RetrievedContext],
        pandas_calc: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify numeric values in an answer against retrieved contexts and Pandas calculations."""
        evidence_text = " ".join(ctx.content for ctx in contexts)
        if pandas_calc:
            evidence_text += " " + str(pandas_calc.get("summary", "")) + " " + str(pandas_calc.get("formula", ""))

        evidence_nums = {self._norm_num(m) for m in _NUMBER_RE.findall(evidence_text)}
        answer_nums = [self._norm_num(m) for m in _NUMBER_RE.findall(answer)]

        verified: list[str] = []
        unverified: list[str] = []
        for num in answer_nums:
            if num in evidence_nums:
                verified.append(num)
            else:
                unverified.append(num)

        return {
            "total_answer_numbers": len(answer_nums),
            "verified_numbers": verified,
            "unverified_numbers": unverified,
            "all_numbers_grounded": len(unverified) == 0,
        }

    @staticmethod
    def _norm_num(token: str) -> str:
        return token.replace(",", "").rstrip("%")
