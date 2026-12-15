"""ChromaDB persistent vector store for multimodal and text-only RAG indexing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb

from backend.embeddings import BaseEmbeddingProvider
from backend.models import ContentType, ProcessedDocument, RetrievedContext
from backend.table_extractor import split_table_markdown_by_rows
from utils.logger import get_logger

logger = get_logger(__name__)


def _collection_suffix(provider: BaseEmbeddingProvider) -> str:
    safe_name = re.sub(r"[^a-zA-Z0-9]+", "_", provider.provider_name).strip("_").lower()
    return f"{safe_name}_{provider.dimension}d"[:48]


class MultimodalVectorStore:
    """Manages ChromaDB collections for multimodal and baseline text-only indexing."""

    def __init__(
        self,
        persist_dir: str | Path,
        embedding_provider: BaseEmbeddingProvider,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        suffix = _collection_suffix(embedding_provider)
        self.multimodal_collection_name = f"mm_rag_{suffix}"
        self.text_only_collection_name = f"txt_rag_{suffix}"

        self.collection = self.client.get_or_create_collection(
            name=self.multimodal_collection_name,
            metadata={"hnsw:space": "cosine", "embedding_provider": embedding_provider.provider_name},
        )
        self.text_only_collection = self.client.get_or_create_collection(
            name=self.text_only_collection_name,
            metadata={"hnsw:space": "cosine", "embedding_provider": embedding_provider.provider_name},
        )

    def index_document(self, processed_doc: ProcessedDocument) -> int:
        """
        Index all text chunks, structured tables (row-safe), and chart/image descriptions
        for a processed document into ChromaDB. Returns number of indexed records.
        """
        doc_id = processed_doc.metadata.doc_id
        self.delete_document(doc_id)

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        # 1. Text chunks
        for chunk in processed_doc.text_chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append(
                {
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "page_number": int(chunk.page_number),
                    "content_type": ContentType.TEXT.value,
                    "original_ref": chunk.chunk_id,
                    "is_ocr": bool(chunk.is_ocr),
                    "extraction_method": chunk.extraction_method,
                }
            )

        # 2. Tables (never split mid-row)
        for tbl in processed_doc.tables:
            row_safe_parts = split_table_markdown_by_rows(tbl, max_chars=1800)
            for part_idx, md_part in enumerate(row_safe_parts):
                rec_id = tbl.table_id if len(row_safe_parts) == 1 else f"{tbl.table_id}_part{part_idx}"
                embed_text = f"{tbl.summary}\n\n{md_part}"
                ids.append(rec_id)
                documents.append(embed_text)
                metadatas.append(
                    {
                        "doc_id": tbl.doc_id,
                        "doc_name": tbl.doc_name,
                        "page_number": int(tbl.page_number),
                        "content_type": ContentType.TABLE.value,
                        "table_id": tbl.table_id,
                        "original_ref": tbl.table_id,
                        "num_rows": int(tbl.num_rows),
                        "num_cols": int(tbl.num_cols),
                    }
                )

        # 3. Charts and images
        for img in processed_doc.images:
            desc_parts = [
                f"{img.content_type.value.capitalize()} ({img.chart_type}) from {img.doc_name} (Page {img.page_number}).",
                img.description.strip(),
            ]
            if img.ocr_text and img.ocr_text.strip() not in img.description:
                desc_parts.append(f"Extracted image text: {img.ocr_text.strip()}")
            embed_text = "\n".join(p for p in desc_parts if p)

            ids.append(img.image_id)
            documents.append(embed_text)
            metadatas.append(
                {
                    "doc_id": img.doc_id,
                    "doc_name": img.doc_name,
                    "page_number": int(img.page_number),
                    "content_type": img.content_type.value,
                    "image_id": img.image_id,
                    "image_path": img.image_path,
                    "original_ref": img.image_path,
                    "chart_type": img.chart_type,
                    "vision_model": img.vision_model,
                }
            )

        if not ids:
            logger.warning("No indexable content for document %s", doc_id)
            return 0

        embeddings = self.embedding_provider.embed_documents(documents)
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Indexed %d multimodal records for %s in ChromaDB.", len(ids), doc_id)
        return len(ids)

    def index_text_only_chunks(
        self,
        doc_id: str,
        doc_name: str,
        page_chunks: list[tuple[int, str]],
    ) -> int:
        """Index plain raw-text chunks into the baseline text-only ChromaDB collection."""
        self.delete_text_only_document(doc_id)
        if not page_chunks:
            return 0

        ids = [f"{doc_id}_txtonly_{i}" for i in range(len(page_chunks))]
        documents = [text for _, text in page_chunks]
        metadatas = [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "page_number": int(page_num),
                "content_type": ContentType.TEXT.value,
                "original_ref": f"{doc_id}_p{page_num}_raw",
            }
            for page_num, _ in page_chunks
        ]
        embeddings = self.embedding_provider.embed_documents(documents)
        self.text_only_collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        query_text: str,
        top_k: int = 6,
        doc_ids: list[str] | None = None,
        content_types: list[str] | None = None,
        text_only_mode: bool = False,
    ) -> list[RetrievedContext]:
        """Run semantic similarity search against ChromaDB."""
        target = self.text_only_collection if text_only_mode else self.collection
        total_count = target.count()
        if total_count == 0:
            return []

        where_filter = self._build_where_filter(doc_ids=doc_ids, content_types=content_types)
        query_vec = self.embedding_provider.embed_query(query_text)
        n_results = min(max(1, top_k), total_count)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            kwargs["where"] = where_filter

        try:
            raw = target.query(**kwargs)
        except Exception as exc:
            logger.warning("Chroma query with filter failed (%s); retrying unfiltered.", exc)
            kwargs.pop("where", None)
            raw = target.query(**kwargs)

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedContext] = []
        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            # Cosine distance -> similarity score in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            ctype_raw = str(meta.get("content_type", "text"))
            try:
                ctype = ContentType(ctype_raw)
            except ValueError:
                ctype = ContentType.TEXT

            results.append(
                RetrievedContext(
                    chunk_id=str(cid),
                    doc_id=str(meta.get("doc_id", "")),
                    doc_name=str(meta.get("doc_name", "")),
                    page_number=int(meta.get("page_number", 1)),
                    content_type=ctype,
                    content=str(doc_text or ""),
                    score=round(similarity, 4),
                    metadata=dict(meta),
                )
            )
        return results

    def _build_where_filter(
        self,
        doc_ids: list[str] | None,
        content_types: list[str] | None,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if doc_ids:
            if len(doc_ids) == 1:
                clauses.append({"doc_id": doc_ids[0]})
            else:
                clauses.append({"doc_id": {"$in": doc_ids}})
        if content_types:
            if len(content_types) == 1:
                clauses.append({"content_type": content_types[0]})
            else:
                clauses.append({"content_type": {"$in": content_types}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def delete_document(self, doc_id: str) -> None:
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass
        self.delete_text_only_document(doc_id)

    def delete_text_only_document(self, doc_id: str) -> None:
        try:
            self.text_only_collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

    def get_stats(self) -> dict[str, Any]:
        return {
            "multimodal_collection": self.multimodal_collection_name,
            "multimodal_record_count": self.collection.count(),
            "text_only_collection": self.text_only_collection_name,
            "text_only_record_count": self.text_only_collection.count(),
            "embedding_provider": self.embedding_provider.provider_name,
        }
