"""AI Chat interface with live mode selector, side-by-side baseline comparison, Pandas verification, and source inspection."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from backend.models import ContentType, DocumentMetadata, RAGResponse
from backend.rag_pipeline import MultimodalRAGPipeline
from frontend.styles import modality_badge_html, render_page_banner
from utils.sample_data import generate_sample_pdfs

_CHAT_MODES = [
    ("all", "✨ All Modalities"),
    ("tables", "📊 Tables & Math"),
    ("visuals", "🖼️ Charts & Visuals"),
    ("compare", "⚖️ Side-by-Side Comparison"),
]


def _render_source_verification(resp: RAGResponse, msg_idx: int, key_prefix: str = "mm") -> None:
    if resp.pandas_calculation:
        pc = resp.pandas_calculation
        st.markdown(
            f"""
            <div class="pandas-box">
                <div class="pandas-label">
                    ✓ Pandas Verified Table Calculation · {html.escape(pc['doc_name'])} (Page {pc['page_number']})
                </div>
                <div class="pandas-formula">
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
                    f"{badge_html} · <span style='opacity:0.75; font-size:0.84rem;'>Relevance: <code>{cit.score:.3f}</code></span>",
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
                            key=f"chat_csv_{key_prefix}_{msg_idx}_{c_idx}",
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


def _render_knowledge_base_strip(docs: list[DocumentMetadata]) -> None:
    cols = st.columns(min(3, len(docs)))
    for idx, doc in enumerate(docs[:6]):
        with cols[idx % len(cols)]:
            visuals = doc.num_charts + doc.num_images
            st.markdown(
                f"""
                <div class="provider-card" style="margin-bottom:0.65rem;">
                    <div class="provider-label">Indexed Document · {doc.total_pages} Pages</div>
                    <div class="provider-value" style="margin-bottom:0.35rem;">📄 {html.escape(doc.doc_name)}</div>
                    <div>
                        {modality_badge_html('text')}<span style="font-size:0.78rem; margin-right:0.5rem;">{doc.num_text_chunks}</span>
                        {modality_badge_html('table')}<span style="font-size:0.78rem; margin-right:0.5rem;">{doc.num_tables}</span>
                        {modality_badge_html('chart')}<span style="font-size:0.78rem;">{visuals}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_empty_capabilities() -> None:
    st.markdown(
        "<div style='font-size:0.82rem; font-weight:700; letter-spacing:0.05em; "
        "text-transform:uppercase; opacity:0.7; margin:0.6rem 0 0.5rem 0;'>Capabilities Ready in This Workspace</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🧮</div>
                <div class="feature-title">Table Lookups &amp; Pandas Math</div>
                <div class="feature-desc">
                    Ask for totals, averages, rankings, multi-year comparisons, or percentage growth.
                    Numerical operations are computed deterministically with Pandas.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📈</div>
                <div class="feature-title">Charts, Plots &amp; Diagrams</div>
                <div class="feature-desc">
                    Query bar charts, line trends, and pie charts extracted from your PDFs.
                    Source verification renders the original figure alongside the answer.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">⚖️</div>
                <div class="feature-title">Side-by-Side RAG Comparison</div>
                <div class="feature-desc">
                    Switch to <b>Side-by-Side Comparison</b> above to test Multimodal RAG against
                    Traditional Text-Only RAG live on any question.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_assistant_entry(entry: dict, m_idx: int) -> None:
    if entry.get("compare_mode") and entry.get("mm_response") and entry.get("txt_response"):
        mm_resp = RAGResponse.model_validate(entry["mm_response"])
        txt_resp = RAGResponse.model_validate(entry["txt_response"])
        col_mm, col_txt = st.columns(2)
        with col_mm:
            st.markdown("#### ✨ Multimodal RAG")
            st.markdown(mm_resp.answer)
            _render_source_verification(mm_resp, m_idx, key_prefix="cmp_mm")
        with col_txt:
            st.markdown("#### 📄 Text-Only Baseline")
            st.markdown(txt_resp.answer)
            _render_source_verification(txt_resp, m_idx, key_prefix="cmp_txt")
    else:
        st.markdown(entry["content"])
        if entry.get("response"):
            resp = RAGResponse.model_validate(entry["response"])
            _render_source_verification(resp, m_idx)


def _export_chat_markdown(messages: list[dict]) -> str:
    lines = ["# Multimodal RAG Conversation Export\n"]
    for msg in messages:
        role = msg.get("role", "user").upper()
        lines.append(f"## {role}")
        lines.append(msg.get("content", ""))
        lines.append("")
    return "\n".join(lines)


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
                <h3 style="margin:0 0 0.35rem 0;">No Documents Indexed Yet</h3>
                <p style="margin:0; font-size:0.9rem;">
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

    # 1. Active Knowledge Base Strip
    _render_knowledge_base_strip(docs)

    # 2. Quick Retrieval Focus Mode Pills
    if "chat_focus_mode" not in st.session_state:
        st.session_state["chat_focus_mode"] = "all"

    m_cols = st.columns(len(_CHAT_MODES))
    for idx, (mode_key, mode_label) in enumerate(_CHAT_MODES):
        is_sel = st.session_state["chat_focus_mode"] == mode_key
        if m_cols[idx].button(
            mode_label,
            key=f"chat_mode_{mode_key}",
            type="primary" if is_sel else "secondary",
            use_container_width=True,
        ):
            st.session_state["chat_focus_mode"] = mode_key
            st.rerun()

    active_mode = st.session_state["chat_focus_mode"]

    with st.expander("⚙️ Advanced Filters (Documents, Modalities, Top-K)", expanded=False):
        f1, f2, f3 = st.columns([2, 1.5, 1])
        with f1:
            doc_options = {f"{d.doc_name} ({d.total_pages}p)": d.doc_id for d in docs}
            selected_labels = st.multiselect("Filter Documents (optional)", list(doc_options.keys()))
            selected_doc_ids = [doc_options[lbl] for lbl in selected_labels] or None
        with f2:
            selected_types = st.multiselect("Content Modalities", ["text", "table", "chart", "image"]) or None
        with f3:
            top_k = st.slider("Top-K Chunks", min_value=2, max_value=12, value=pipeline.settings.top_k_results)

    if selected_types is None:
        if active_mode == "tables":
            selected_types = ["table", "text"]
        elif active_mode == "visuals":
            selected_types = ["chart", "image", "text"]

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    if not st.session_state["chat_messages"]:
        _render_empty_capabilities()
    else:
        act1, act2, _ = st.columns([1.1, 1.2, 3.7])
        if act1.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state["chat_messages"] = []
            st.rerun()
        act2.download_button(
            "⬇️ Export Chat (.md)",
            data=_export_chat_markdown(st.session_state["chat_messages"]),
            file_name="multimodal_rag_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

    for m_idx, entry in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant":
                _render_assistant_entry(entry, m_idx)
            else:
                st.markdown(entry["content"])

    active_question = st.chat_input("Ask a question about your uploaded PDFs, tables, charts, or scanned pages...")

    if active_question:
        st.session_state["chat_messages"].append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["chat_messages"][:-1]
        ]

        with st.chat_message("assistant"):
            if active_mode == "compare":
                with st.spinner("Running Multimodal RAG & Text-Only RAG side-by-side..."):
                    mm_resp = pipeline.query(
                        question=active_question,
                        top_k=top_k,
                        doc_ids=selected_doc_ids,
                        content_types=selected_types,
                        chat_history=history_for_llm,
                        text_only_mode=False,
                    )
                    txt_resp = pipeline.query(
                        question=active_question,
                        top_k=top_k,
                        doc_ids=selected_doc_ids,
                        chat_history=history_for_llm,
                        text_only_mode=True,
                    )
                entry = {
                    "role": "assistant",
                    "content": mm_resp.answer,
                    "compare_mode": True,
                    "mm_response": mm_resp.model_dump(),
                    "txt_response": txt_resp.model_dump(),
                }
                _render_assistant_entry(entry, len(st.session_state["chat_messages"]))
            else:
                with st.spinner("Searching multimodal index and generating grounded answer..."):
                    resp = pipeline.query(
                        question=active_question,
                        top_k=top_k,
                        doc_ids=selected_doc_ids,
                        content_types=selected_types,
                        chat_history=history_for_llm,
                        text_only_mode=False,
                    )
                entry = {
                    "role": "assistant",
                    "content": resp.answer,
                    "response": resp.model_dump(),
                }
                _render_assistant_entry(entry, len(st.session_state["chat_messages"]))

        st.session_state["chat_messages"].append(entry)
