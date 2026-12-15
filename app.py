"""Streamlit SaaS application entry point for Multimodal RAG for Tables and Images."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from backend.rag_pipeline import MultimodalRAGPipeline
from frontend.chat import render_chat
from frontend.dashboard import render_dashboard
from frontend.document_explorer import render_document_explorer
from frontend.evaluation import render_evaluation
from frontend.upload import render_upload
from utils.config import Settings, get_settings


st.set_page_config(
    page_title="Multimodal RAG | Tables & Images",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #0284C7 100%);
            color: #F8FAFC;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        [data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.2);
            padding: 0.85rem 1rem;
            border-radius: 12px;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cached_pipeline() -> MultimodalRAGPipeline:
    return MultimodalRAGPipeline(get_settings())


def _render_sidebar(pipeline: MultimodalRAGPipeline) -> str:
    st.sidebar.title("Multimodal RAG")
    st.sidebar.caption("Tables · Charts · Images · Scanned OCR")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Document Upload",
            "AI Chat",
            "Document Explorer",
            "Evaluation Dashboard",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    stats = pipeline.get_dashboard_stats()
    st.sidebar.markdown(
        f"**Active Providers**\n"
        f"- LLM: `{stats['providers']['llm']}`\n"
        f"- Vision: `{stats['providers']['vision']}`\n"
        f"- Embeddings: `{stats['providers']['embedding']}`"
    )

    with st.sidebar.expander("Configure AI Providers (Session)", expanded=False):
        st.caption("Keys stay in memory for this session only and are never saved to disk.")
        base = get_settings()
        prov_mode = st.selectbox(
            "Provider Mode",
            ["auto", "openai", "gemini", "ollama", "extractive / local"],
            index=0,
        )
        openai_key = st.text_input("OpenAI API Key (optional)", type="password", value="")
        gemini_key = st.text_input("Gemini API Key (optional)", type="password", value="")
        ollama_url = st.text_input("Ollama Base URL", value=base.ollama_base_url)

        if st.button("Apply Provider Settings", use_container_width=True):
            llm_pref = "extractive" if prov_mode == "extractive / local" else prov_mode
            vis_pref = "local_ocr" if prov_mode == "extractive / local" else prov_mode
            emb_pref = "local" if prov_mode in {"ollama", "extractive / local"} else prov_mode

            new_settings = Settings(
                llm_provider=llm_pref,
                vision_provider=vis_pref,
                embedding_provider=emb_pref,
                openai_api_key=openai_key.strip() or base.openai_api_key,
                gemini_api_key=gemini_key.strip() or base.gemini_api_key,
                ollama_base_url=ollama_url.strip() or base.ollama_base_url,
            )
            new_settings.ensure_directories()
            pipeline.reload_providers(new_settings)
            st.success("Providers updated for current session.")
            st.rerun()

    return page


def main() -> None:
    pipeline = get_cached_pipeline()
    page = _render_sidebar(pipeline)

    if page == "Dashboard":
        render_dashboard(pipeline)
    elif page == "Document Upload":
        render_upload(pipeline)
    elif page == "AI Chat":
        render_chat(pipeline)
    elif page == "Document Explorer":
        render_document_explorer(pipeline)
    elif page == "Evaluation Dashboard":
        render_evaluation(pipeline)


if __name__ == "__main__":
    main()
