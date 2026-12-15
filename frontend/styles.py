"""Shared CSS styles, badges, and UI card components for the Multimodal RAG Streamlit SaaS UI."""

from __future__ import annotations

import html
import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }

        /* Hero Banner */
        .hero-card {
            position: relative;
            background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.22), transparent 45%),
                        linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #172554 100%);
            border: 1px solid rgba(96, 165, 250, 0.28);
            color: #F8FAFC;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            margin-bottom: 1.5rem;
            box-shadow: 0 16px 36px rgba(2, 6, 23, 0.45);
        }
        .hero-pill {
            display: inline-block;
            background: rgba(59, 130, 246, 0.18);
            border: 1px solid rgba(96, 165, 250, 0.4);
            color: #93C5FD;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }
        .hero-title {
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #FFFFFF 0%, #BAE6FD 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub {
            margin: 0.55rem 0 0 0;
            font-size: 0.98rem;
            line-height: 1.55;
            color: #CBD5E1;
            max-width: 820px;
        }

        /* Page Sub-header Banner */
        .page-banner {
            background: linear-gradient(90deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.95) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid #3B82F6;
            padding: 1.15rem 1.4rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
        }
        .page-banner h2 {
            margin: 0;
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .page-banner p {
            margin: 0.3rem 0 0 0;
            font-size: 0.9rem;
            color: #94A3B8;
        }

        /* Metric Cards */
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-top: 3px solid #3B82F6;
            padding: 1rem 1.15rem;
            border-radius: 14px;
            box-shadow: 0 6px 16px rgba(2, 6, 23, 0.25);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(96, 165, 250, 0.45);
        }

        /* Feature / Architecture Cards */
        .feature-card {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            height: 100%;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .feature-card:hover {
            border-color: rgba(59, 130, 246, 0.5);
            transform: translateY(-2px);
        }
        .feature-icon {
            font-size: 1.45rem;
            margin-bottom: 0.4rem;
        }
        .feature-title {
            font-weight: 700;
            font-size: 0.98rem;
            color: #F1F5F9;
            margin-bottom: 0.3rem;
        }
        .feature-desc {
            font-size: 0.84rem;
            color: #94A3B8;
            line-height: 1.45;
        }

        /* Status & Provider Cards */
        .provider-card {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .provider-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }
        .provider-value {
            font-size: 0.88rem;
            font-weight: 600;
            color: #E2E8F0;
            word-break: break-word;
        }

        /* Modality Badges */
        .mm-badge {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-right: 0.35rem;
        }
        .badge-text { background: rgba(59, 130, 246, 0.2); color: #93C5FD; border: 1px solid rgba(59, 130, 246, 0.45); }
        .badge-table { background: rgba(16, 185, 129, 0.2); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.45); }
        .badge-chart { background: rgba(168, 85, 247, 0.2); color: #D8B4FE; border: 1px solid rgba(168, 85, 247, 0.45); }
        .badge-image { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.45); }
        .badge-ocr { background: rgba(236, 72, 153, 0.2); color: #F9A8D4; border: 1px solid rgba(236, 72, 153, 0.45); }

        /* Pandas Verified Banner */
        .pandas-box {
            background: linear-gradient(90deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.85) 100%);
            border: 1px solid rgba(16, 185, 129, 0.4);
            border-left: 4px solid #10B981;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            margin: 0.65rem 0;
        }

        /* Empty-State Onboarding Card */
        .cta-box {
            background: radial-gradient(circle at left, rgba(59, 130, 246, 0.16), transparent 60%),
                        rgba(30, 41, 59, 0.65);
            border: 1px dashed rgba(96, 165, 250, 0.45);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin: 1rem 0 1.25rem 0;
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1120 0%, #0F172A 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .sidebar-brand {
            padding: 0.4rem 0 0.6rem 0;
        }
        .sidebar-brand-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: -0.02em;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8;
        }

        /* Primary buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #0284C7 100%);
            border: none;
            border-radius: 10px;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
        }
        .stButton > button {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-banner">
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def modality_badge_html(content_type: str) -> str:
    ct = content_type.lower()
    cls = {
        "text": "badge-text",
        "table": "badge-table",
        "chart": "badge-chart",
        "image": "badge-image",
        "ocr": "badge-ocr",
    }.get(ct, "badge-text")
    return f'<span class="mm-badge {cls}">{html.escape(ct.upper())}</span>'
