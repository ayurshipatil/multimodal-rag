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
from frontend.styles import inject_custom_css
from frontend.upload import render_upload
from utils.config import Settings, get_settings


st.set_page_config(
    page_title="Multimodal RAG | Tables & Images",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "dark"

inject_custom_css(st.session_state["theme_mode"])

_NAV_PAGES = [
    ("Dashboard", "📊", "Dashboard"),
    ("Document Upload", "📤", "Document Upload"),
    ("AI Chat", "💬", "AI Chat & Citations"),
    ("Document Explorer", "🗂️", "Document Explorer"),
    ("Evaluation Dashboard", "📈", "Evaluation Benchmark"),
]


@st.cache_resource
def get_cached_pipeline() -> MultimodalRAGPipeline:
    return MultimodalRAGPipeline(get_settings())


def _render_sidebar(pipeline: MultimodalRAGPipeline) -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand-card">
            <div class="sidebar-brand-title">📊 Multimodal RAG</div>
            <div class="sidebar-brand-sub">
                <span class="status-dot"></span>Tables · Charts · Images · OCR
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Light / Dark Mode Toggle Button
    is_dark = st.session_state.get("theme_mode", "dark") == "dark"
    t_col1, t_col2 = st.sidebar.columns(2)
    if t_col1.button(
        "☀️ Light",
        key="theme_light_btn",
        type="secondary" if is_dark else "primary",
        use_container_width=True,
    ):
        st.session_state["theme_mode"] = "light"
        st.rerun()
    if t_col2.button(
        "🌙 Dark",
        key="theme_dark_btn",
        type="primary" if is_dark else "secondary",
        use_container_width=True,
    ):
        st.session_state["theme_mode"] = "dark"
        st.rerun()

    st.sidebar.markdown(
        "<div style='font-size:0.72rem; font-weight:700; letter-spacing:0.06em; "
        "text-transform:uppercase; opacity:0.65; margin:0.75rem 0 0.35rem 0;'>Workspace</div>",
        unsafe_allow_html=True,
    )

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"

    current_page = st.session_state["nav_page"]
    for key, icon, label in _NAV_PAGES:
        is_active = current_page == key
        btn_label = f"{icon}  {label}"
        if st.sidebar.button(
            btn_label,
            key=f"nav_btn_{key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = key
            st.rerun()

    st.sidebar.divider()
    stats = pipeline.get_dashboard_stats()
    st.sidebar.markdown(
        f"""
        <div class="provider-card" style="margin-bottom:0.75rem;">
            <div class="provider-label">Workspace Index</div>
            <div class="provider-value">
                {stats['total_documents']} Docs · {stats['total_pages']} Pages · {stats['total_tables']} Tables · {stats['total_charts_and_images']} Visuals
            </div>
        </div>
        <div class="provider-card">
            <div class="provider-label">Active AI Stack</div>
            <div class="provider-value" style="font-size:0.8rem; line-height:1.55;">
                <b>LLM:</b> {stats['providers']['llm']}<br/>
                <b>Vision:</b> {stats['providers']['vision']}<br/>
                <b>Embed:</b> {stats['providers']['embedding']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.write("")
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

    return st.session_state["nav_page"]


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
