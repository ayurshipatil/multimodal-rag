"""Dashboard view displaying portfolio KPIs, modality breakdown, and system status."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from backend.rag_pipeline import MultimodalRAGPipeline


def render_dashboard(pipeline: MultimodalRAGPipeline) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1 style="margin:0; font-size:1.9rem;">Multimodal RAG for Tables &amp; Images</h1>
            <p style="margin:0.4rem 0 0 0; opacity:0.88;">
                Document intelligence pipeline combining PyMuPDF &amp; RapidOCR text extraction, structure-preserving
                table parsing with Pandas numerical computation, Vision-based chart &amp; figure analysis, and
                ChromaDB semantic retrieval with page-level source verification.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stats = pipeline.get_dashboard_stats()
    docs = pipeline.list_documents()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents Uploaded", stats["total_documents"])
    col2.metric("Pages Processed", stats["total_pages"], help=f"Scanned OCR pages: {stats['scanned_pages_count']}")
    col3.metric("Tables Extracted", stats["total_tables"])
    col4.metric(
        "Charts & Images Analyzed",
        stats["total_charts_and_images"],
        help=f"Charts: {stats['total_charts']} | Images: {stats['total_images']}",
    )

    st.markdown("### Active Pipeline Configuration")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.info(f"**LLM Provider**\n\n`{stats['providers']['llm']}`")
    p_col2.info(f"**Vision Provider**\n\n`{stats['providers']['vision']}`")
    p_col3.info(f"**Embeddings**\n\n`{stats['providers']['embedding']}`")
    p_col4.info(
        f"**Vector Store Records**\n\n"
        f"Multimodal: `{stats['vector_store']['multimodal_record_count']}` | "
        f"Text-Only: `{stats['vector_store']['text_only_record_count']}`"
    )

    if not docs:
        st.warning(
            "No documents indexed yet. Use **Document Upload** in the sidebar or click "
            "**Load Sample PDFs** to ingest the bundled financial and retail analytics reports."
        )
        return

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        modality_df = pd.DataFrame(
            [
                {"Modality": "Text Chunks", "Count": stats["total_text_chunks"]},
                {"Modality": "Tables", "Count": stats["total_tables"]},
                {"Modality": "Charts", "Count": stats["total_charts"]},
                {"Modality": "Images", "Count": stats["total_images"]},
            ]
        )
        fig = px.bar(
            modality_df,
            x="Modality",
            y="Count",
            color="Modality",
            title="Indexed Content Breakdown by Modality",
            text_auto=True,
            color_discrete_sequence=["#2563EB", "#0EA5E9", "#10B981", "#F59E0B"],
        )
        fig.update_layout(showlegend=False, height=340, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        doc_df = pd.DataFrame(
            [
                {
                    "Document": d.doc_name,
                    "Pages": d.total_pages,
                    "Tables": d.num_tables,
                    "Charts/Images": d.num_charts + d.num_images,
                    "Parse Time (s)": d.processing_time_sec,
                }
                for d in docs
            ]
        )
        fig2 = px.bar(
            doc_df,
            x="Document",
            y="Parse Time (s)",
            title="PDF Processing Time per Document (seconds)",
            text_auto=True,
            color_discrete_sequence=["#6366F1"],
        )
        fig2.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Indexed Document Summary")
    summary_rows = [
        {
            "Document Name": d.doc_name,
            "Pages": d.total_pages,
            "Scanned (OCR)": len(d.scanned_pages),
            "Text Chunks": d.num_text_chunks,
            "Tables": d.num_tables,
            "Charts": d.num_charts,
            "Images": d.num_images,
            "Parse Time (s)": d.processing_time_sec,
            "Status": d.status,
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
