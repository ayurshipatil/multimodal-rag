"""Document Explorer view to inspect pages, extracted tables, charts, and OCR outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from backend.rag_pipeline import MultimodalRAGPipeline
from frontend.styles import modality_badge_html, render_page_banner
from utils.sample_data import generate_sample_pdfs


def render_document_explorer(pipeline: MultimodalRAGPipeline) -> None:
    render_page_banner(
        "🗂️ Document Explorer",
        "Inspect extracted narrative text, scanned OCR pages, structured tables (with CSV export), "
        "and analyzed charts or figures page by page.",
    )

    docs = pipeline.list_documents()
    if not docs:
        st.markdown(
            """
            <div class="cta-box">
                <h3 style="margin:0 0 0.35rem 0; color:#F8FAFC;">No Documents to Inspect</h3>
                <p style="margin:0; color:#CBD5E1; font-size:0.9rem;">
                    Load the sample reports or upload a PDF first to inspect extracted pages, tables, and charts.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Load Sample Reports", type="primary"):
            with st.spinner("Generating and indexing sample PDFs..."):
                for p in generate_sample_pdfs(pipeline.settings.samples_dir):
                    pipeline.ingest_file(p)
            st.rerun()
        return

    doc_map = {
        f"{d.doc_name} ({d.total_pages} pages · {d.num_tables} tables · {d.num_charts + d.num_images} visuals)": d.doc_id
        for d in docs
    }
    selected_label = st.selectbox("Select an indexed document", list(doc_map.keys()))
    doc_id = doc_map[selected_label]
    doc = pipeline.get_document(doc_id)

    if doc is None:
        st.error("Unable to load document details.")
        return

    m = doc.metadata
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pages", m.total_pages)
    c2.metric("Text Chunks", m.num_text_chunks)
    c3.metric("Tables", m.num_tables)
    c4.metric("Charts & Images", m.num_charts + m.num_images)
    c5.metric("Parse Time", f"{m.processing_time_sec:.2f}s")

    if m.scanned_pages:
        st.info(f"OCR applied to scanned pages: `{m.scanned_pages}`")

    with st.columns([4, 1])[1]:
        if st.button("🗑️ Delete Document", type="secondary", use_container_width=True):
            pipeline.delete_document(doc_id)
            st.success(f"Deleted `{m.doc_name}` from storage and ChromaDB.")
            st.rerun()

    tab_pages, tab_tables, tab_visuals = st.tabs(
        [
            "Browse by Page",
            f"All Tables ({len(doc.tables)})",
            f"All Charts & Images ({len(doc.images)})",
        ]
    )

    with tab_pages:
        page_num = st.slider("Page Number", min_value=1, max_value=max(1, m.total_pages), value=1)
        page_chunks = [c for c in doc.text_chunks if c.page_number == page_num]
        page_tables = [t for t in doc.tables if t.page_number == page_num]
        page_images = [i for i in doc.images if i.page_number == page_num]

        st.subheader(f"Page {page_num} Content")
        st.markdown(f"**Text Chunks ({len(page_chunks)})**")
        if not page_chunks:
            st.caption("No standalone narrative text extracted on this page.")
        for ch in page_chunks:
            badge_html = modality_badge_html("ocr" if ch.is_ocr else "text")
            st.markdown(
                f"{badge_html} <span style='color:#94A3B8; font-size:0.84rem;'>{ch.extraction_method}</span>",
                unsafe_allow_html=True,
            )
            st.write(ch.text)

        if page_tables:
            st.markdown(f"**Extracted Tables ({len(page_tables)})**")
            for tbl in page_tables:
                st.markdown(
                    modality_badge_html("table") + f" `{tbl.table_id}` ({tbl.extraction_method})",
                    unsafe_allow_html=True,
                )
                st.dataframe(pd.DataFrame(tbl.rows, columns=tbl.headers), use_container_width=True, hide_index=True)

        if page_images:
            st.markdown(f"**Charts & Images ({len(page_images)})**")
            for img in page_images:
                ic1, ic2 = st.columns([1, 1.5])
                with ic1:
                    if Path(img.image_path).exists():
                        st.image(img.image_path, use_container_width=True)
                with ic2:
                    st.markdown(
                        modality_badge_html(img.content_type.value)
                        + f" `{img.chart_type}` · `{img.vision_model}`",
                        unsafe_allow_html=True,
                    )
                    st.write(img.description)

    with tab_tables:
        if not doc.tables:
            st.write("No tables extracted from this document.")
        for tbl in doc.tables:
            st.markdown(
                modality_badge_html("table") + f" **Page {tbl.page_number} · `{tbl.table_id}`**",
                unsafe_allow_html=True,
            )
            st.caption(tbl.summary)
            st.dataframe(pd.DataFrame(tbl.rows, columns=tbl.headers), use_container_width=True, hide_index=True)
            with st.expander("View Markdown & Download CSV"):
                st.code(tbl.markdown, language="markdown")
                st.download_button(
                    label=f"Download {tbl.table_id}.csv",
                    data=tbl.csv,
                    file_name=f"{tbl.table_id}.csv",
                    mime="text/csv",
                    key=f"exp_csv_{tbl.table_id}",
                )

    with tab_visuals:
        if not doc.images:
            st.write("No charts or images extracted from this document.")
        for img in doc.images:
            st.markdown(
                modality_badge_html(img.content_type.value)
                + f" **Page {img.page_number} · `{img.chart_type}`**",
                unsafe_allow_html=True,
            )
            vc1, vc2 = st.columns([1, 1.5])
            with vc1:
                if Path(img.image_path).exists():
                    st.image(img.image_path, use_container_width=True)
            with vc2:
                st.markdown(f"**Vision Model**: `{img.vision_model}` (`{img.vision_status}`)")
                st.write(img.description)
                if img.ocr_text:
                    with st.expander("Extracted OCR Text"):
                        st.text(img.ocr_text)
