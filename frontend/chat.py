"""AI Chat interface with suggested questions, Pandas verification, and source inspection."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from backend.models import ContentType, RAGResponse
from backend.rag_pipeline import MultimodalRAGPipeline
from frontend.styles import modality_badge_html, render_page_banner
from utils.sample_data import generate_sample_pdfs

_SUGGESTED_QUESTIONS = [
    "What was Acme's total revenue in 2024?",
    "What is the percentage increase in Acme's net profit from 2023 to 2024?",
    "Which business segment had the highest 2024 profit?",
    "Compare 2024 revenue between Cloud and Hardware segments.",
    "According to the quarterly trajectory line chart, what were revenue and net profit in Q4 24?",
    "What was Acme's confirmed R&D investment in 2024 according to the scanned audit memo?",
]


def _render_source_verification(resp: RAGResponse, msg_idx: int) -> None:
    if resp.pandas_calculation:
        pc = resp.pandas_calculation
        st.markdown(
            f"""
            <div class="pandas-box">
                <div style="font-size:0.78rem; font-weight:700; color:#6EE7B7; text-transform:uppercase; letter-spacing:0.04em;">
                    ✓ Pandas Verified Table Calculation · {html.escape(pc['doc_name'])} (Page {pc['page_number']})
                </div>
                <div style="margin-top:0.35rem; font-family:monospace; font-size:0.88rem; color:#F8FAFC;">
                    {html.escape(pc['formula'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    meta_parts = [f"Model: `{resp.model_used}`", f"Latency: `{resp.latency_sec:.3f}s`"]
    if resp.token_usage:
        meta_parts.append(f"Tokens: `{resp.token_usage.get('total_tokens', 0)}`")
    if resp.estimated_cost_usd is not None:
        meta_parts.append(f"Est. Cost: `${resp.estimated_cost_usd:.6f}`")
    st.caption(" · ".join(meta_parts))

    if resp.citations:
        with st.expander(f"🔎 Source Verification ({len(resp.citations)} cited sources)", expanded=True):
            for c_idx, cit in enumerate(resp.citations):
                badge_html = modality_badge_html(cit.content_type.value)
                st.markdown(
                    f"**[{c_idx + 1}] `{cit.doc_name}` — Page {cit.page_number}** · "
                    f"{badge_html} · <span style='color:#94A3B8; font-size:0.84rem;'>Relevance: <code>{cit.score:.3f}</code></span>",
                    unsafe_allow_html=True,
                )
                if cit.content_type == ContentType.TABLE and cit.table_markdown:
                    st.markdown(cit.table_markdown)
                    if cit.table_csv:
                        st.download_button(
                            "Download Source CSV",
                            data=cit.table_csv,
                            file_name=f"{cit.table_id or 'table'}.csv",
                            mime="text/csv",
                            key=f"chat_csv_{msg_idx}_{c_idx}",
                        )
                elif cit.content_type in {ContentType.CHART, ContentType.IMAGE} and cit.image_path:
                    cols = st.columns([1, 1.5])
                    with cols[0]:
                        if Path(cit.image_path).exists():
                            st.image(cit.image_path, use_container_width=True)
                    with cols[1]:
                        if cit.vision_model:
                            st.caption(f"Analyzed by `{cit.vision_model}`")
                        st.write(cit.snippet)
                else:
                    st.write(cit.snippet)
                if c_idx < len(resp.citations) - 1:
                    st.divider()

    if resp.retrieved_contexts:
        with st.expander(f"🧩 Retrieved Context Viewer ({len(resp.retrieved_contexts)} raw chunks)", expanded=False):
            for r_idx, ctx in enumerate(resp.retrieved_contexts, start=1):
                st.markdown(
                    f"**Chunk {r_idx}** · `{ctx.doc_name}` p.{ctx.page_number} · "
                    + modality_badge_html(ctx.content_type.value)
                    + f" · score `{ctx.score:.4f}`",
                    unsafe_allow_html=True,
                )
                st.code(ctx.content[:1200], language="markdown")


def render_chat(pipeline: MultimodalRAGPipeline) -> None:
    render_page_banner(
        "💬 AI Chat & Source Verification",
        "Ask questions across text, tables, charts, and scanned OCR pages. "
        "Every answer includes exact document citations, tables, and extracted visuals.",
    )

    docs = pipeline.list_documents()
    if not docs:
        st.markdown(
            """
            <div class="cta-box">
                <h3 style="margin:0 0 0.35rem 0; color:#F8FAFC;">No Documents Indexed Yet</h3>
                <p style="margin:0; color:#CBD5E1; font-size:0.9rem;">
                    Load the sample financial &amp; retail reports right here to start chatting immediately,
                    or upload your own PDFs in the <b>Document Upload</b> tab.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Load Sample Reports & Start Chatting", type="primary"):
            with st.spinner("Generating and indexing sample PDFs..."):
                for p in generate_sample_pdfs(pipeline.settings.samples_dir):
                    pipeline.ingest_file(p)
            st.rerun()
        return

    with st.expander("⚙️ Query Filters & Retrieval Options", expanded=False):
        f1, f2, f3, f4 = st.columns([2, 1.5, 1, 1])
        with f1:
            doc_options = {f"{d.doc_name} ({d.total_pages}p)": d.doc_id for d in docs}
            selected_labels = st.multiselect("Filter Documents (optional)", list(doc_options.keys()))
            selected_doc_ids = [doc_options[lbl] for lbl in selected_labels] or None
        with f2:
            selected_types = st.multiselect("Content Modalities", ["text", "table", "chart", "image"]) or None
        with f3:
            top_k = st.slider("Top-K Chunks", min_value=2, max_value=12, value=pipeline.settings.top_k_results)
        with f4:
            text_only_mode = st.checkbox("Text-Only Baseline", value=False, help="Compare against plain text-only RAG")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    st.markdown("**Try a Suggested Question:**")
    s_cols = st.columns(3)
    triggered_question: str | None = None
    for idx, q_text in enumerate(_SUGGESTED_QUESTIONS):
        if s_cols[idx % 3].button(q_text, key=f"sugg_{idx}", use_container_width=True):
            triggered_question = q_text

    if st.session_state["chat_messages"]:
        col_clear, _ = st.columns([1, 4])
        if col_clear.button("🗑️ Clear Conversation"):
            st.session_state["chat_messages"] = []
            st.rerun()

    for m_idx, entry in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry["role"] == "assistant" and entry.get("response"):
                resp = RAGResponse.model_validate(entry["response"])
                _render_source_verification(resp, m_idx)

    user_input = st.chat_input("Ask a question about your uploaded PDFs, tables, charts, or scanned pages...")
    active_question = triggered_question or user_input

    if active_question:
        st.session_state["chat_messages"].append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"][:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Searching multimodal index and generating grounded answer..."):
                resp = pipeline.query(
                    question=active_question,
                    top_k=top_k,
                    doc_ids=selected_doc_ids,
                    content_types=selected_types,
                    chat_history=history_for_llm,
                    text_only_mode=text_only_mode,
                )
            st.markdown(resp.answer)
            _render_source_verification(resp, len(st.session_state["chat_messages"]))

        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": resp.answer, "response": resp.model_dump()}
        )
