"""Document Upload & Processing view with progress tracking and extracted preview."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backend.models import ProcessedDocument
from backend.pdf_processor import PDFValidationError
from backend.rag_pipeline import MultimodalRAGPipeline
from utils.sample_data import generate_sample_pdfs


def _render_processed_preview(doc: ProcessedDocument) -> None:
    m = doc.metadata
    st.success(
        f"Processed **{m.doc_name}** (`{m.total_pages}` pages, `{m.num_text_chunks}` text chunks, "
        f"`{m.num_tables}` tables, `{m.num_charts}` charts, `{m.num_images}` images) in `{m.processing_time_sec:.2f}s`."
    )
    if m.scanned_pages:
        st.info(f"OCR automatically applied to scanned pages: `{m.scanned_pages}`")

    tab_txt, tab_tbl, tab_img = st.tabs(
        [
            f"Text Chunks ({len(doc.text_chunks)})",
            f"Tables ({len(doc.tables)})",
            f"Charts & Images ({len(doc.images)})",
        ]
    )

    with tab_txt:
        if not doc.text_chunks:
            st.write("No text chunks extracted.")
        for ch in doc.text_chunks[:12]:
            badge = "OCR" if ch.is_ocr else "Native"
            with st.expander(f"Page {ch.page_number} · {badge} ({ch.char_count} chars)", expanded=False):
                st.write(ch.text)

    with tab_tbl:
        if not doc.tables:
            st.write("No tables detected in this document.")
        for tbl in doc.tables:
            with st.expander(
                f"Page {tbl.page_number} · {tbl.table_id} ({tbl.num_rows} rows × {tbl.num_cols} cols)",
                expanded=True,
            ):
                df = pd.DataFrame(tbl.rows, columns=tbl.headers)
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(tbl.summary)
                st.download_button(
                    label=f"Download CSV ({tbl.table_id}.csv)",
                    data=tbl.csv,
                    file_name=f"{tbl.table_id}.csv",
                    mime="text/csv",
                    key=f"dl_csv_{tbl.table_id}",
                )

    with tab_img:
        if not doc.images:
            st.write("No charts or images extracted from this document.")
        for img in doc.images:
            with st.expander(
                f"Page {img.page_number} · {img.content_type.value.upper()} ({img.chart_type})",
                expanded=True,
            ):
                c1, c2 = st.columns([1, 1.4])
                with c1:
                    if Path(img.image_path).exists():
                        st.image(img.image_path, use_container_width=True)
                with c2:
                    st.markdown(f"**Vision Model**: `{img.vision_model}` (`{img.vision_status}`)")
                    st.markdown(f"**Description**:\n\n{img.description}")
                    if img.ocr_text:
                        st.text_area("OCR Text", value=img.ocr_text, height=110, disabled=True, key=f"ocr_{img.image_id}")


def render_upload(pipeline: MultimodalRAGPipeline) -> None:
    st.header("Document Upload & Multimodal Extraction")
    st.caption(
        f"Upload one or more PDF files (max `{pipeline.settings.max_file_size_mb} MB` per file). "
        "Tables, charts, images, and scanned pages are automatically extracted, analyzed, and indexed in ChromaDB."
    )

    uploaded_files = st.file_uploader(
        "Drag and drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process & Index Uploaded PDFs", type="primary"):
        last_docs: list[ProcessedDocument] = []
        for idx, file_obj in enumerate(uploaded_files, start=1):
            st.subheader(f"Processing ({idx}/{len(uploaded_files)}): {file_obj.name}")
            prog_bar = st.progress(0.0, text="Starting validation...")

            def _on_progress(msg: str, pct: float, bar=prog_bar) -> None:
                bar.progress(min(1.0, max(0.0, pct)), text=msg)

            try:
                raw_bytes = file_obj.getvalue()
                processed = pipeline.ingest_bytes(raw_bytes, file_obj.name, progress_callback=_on_progress)
                last_docs.append(processed)
            except PDFValidationError as exc:
                prog_bar.empty()
                st.error(f"Validation failed for `{file_obj.name}`: {exc}")
            except Exception as exc:
                prog_bar.empty()
                st.error(f"Error processing `{file_obj.name}`: {exc}")

        if last_docs:
            st.session_state["last_uploaded_docs"] = [d.metadata.doc_id for d in last_docs]

    st.divider()
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        st.markdown("#### Need test documents? Load the built-in portfolio sample PDFs")
        st.caption(
            "Generates & indexes `acme_annual_financial_report_2024.pdf` (4 pages with tables, bar/line/pie charts, "
            "and a scanned audit memo page) and `global_retail_metrics_2024.pdf`."
        )
    with col_s2:
        if st.button("Generate & Load Sample PDFs", use_container_width=True):
            with st.spinner("Generating and indexing sample PDFs..."):
                paths = generate_sample_pdfs(pipeline.settings.samples_dir)
                ingested_ids: list[str] = []
                for p in paths:
                    doc = pipeline.ingest_file(p)
                    ingested_ids.append(doc.metadata.doc_id)
                st.session_state["last_uploaded_docs"] = ingested_ids
                st.rerun()

    recent_ids = st.session_state.get("last_uploaded_docs", [])
    if recent_ids:
        st.markdown("### Extracted Document Preview")
        for doc_id in recent_ids:
            doc = pipeline.get_document(doc_id)
            if doc is not None:
                _render_processed_preview(doc)
