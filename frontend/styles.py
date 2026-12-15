"""Shared CSS styles, Light/Dark theme support, badges, and Plotly theme helpers."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st


def get_theme_mode() -> str:
    return str(st.session_state.get("theme_mode", "dark"))


def apply_plotly_theme(fig: Any) -> Any:
    """Apply consistent transparent background and legible font/grid colors for Light or Dark mode."""
    is_light = get_theme_mode() == "light"
    font_color = "#0F172A" if is_light else "#E2E8F0"
    grid_color = "rgba(15, 23, 42, 0.08)" if is_light else "rgba(148, 163, 184, 0.14)"
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=font_color,
        title_font_color=font_color,
        xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        legend=dict(font=dict(color=font_color)),
    )
    return fig


def inject_custom_css(theme: str = "dark") -> None:
    is_light = theme == "light"

    if is_light:
        vars_css = """
            --bg-app: #F8FAFC;
            --bg-sidebar: #FFFFFF;
            --border-subtle: #E2E8F0;
            --text-main: #0F172A;
            --text-muted: #475569;
            --card-bg: #FFFFFF;
            --card-bg-soft: #FFFFFF;
            --hero-bg: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0284C7 100%);
            --hero-border: #1D4ED8;
            --banner-bg: #FFFFFF;
            --pandas-bg: linear-gradient(90deg, #ECFDF5 0%, #FFFFFF 100%);
            --pandas-text: #064E3B;
            --pandas-label: #047857;
            --cta-bg: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%);
            --nav-inactive-bg: #F8FAFC;
            --nav-inactive-hover: #EFF6FF;
            --nav-inactive-text: #1E293B;
            --shadow-card: 0 2px 10px rgba(15, 23, 42, 0.05);
        """
        mode_specific_css = """
            /* Root & Chrome */
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
            [data-testid="stMainBlockContainer"] {
                background-color: #F8FAFC !important;
                color: #0F172A !important;
            }
            [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {
                background-color: rgba(248, 250, 252, 0.96) !important;
                color: #0F172A !important;
            }
            [data-testid="stHeader"] button, [data-testid="stHeader"] svg,
            [data-testid="stSidebarHeader"] button, [data-testid="stSidebarHeader"] svg {
                color: #334155 !important;
                fill: #334155 !important;
            }
            [data-testid="stSidebarHeader"], [data-testid="stSidebarContent"] {
                background-color: #FFFFFF !important;
            }
            [data-testid="stBottom"],
            [data-testid="stBottom"] > div,
            [data-testid="stBottom"] > div > div,
            [data-testid="stBottomBlockContainer"] {
                background-color: #F8FAFC !important;
                border-top: 1px solid #E2E8F0 !important;
            }

            /* Scoped Typography (never overrides primary buttons or dark hero cards) */
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
            [data-testid="stMain"] [data-testid="stCaptionContainer"],
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] small,
            [data-testid="stSidebar"] label,
            [data-testid="stMain"] label {
                color: #0F172A !important;
            }
            [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
                color: #475569 !important;
            }
            [data-testid="stMain"] [data-testid="stMarkdownContainer"] code,
            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code {
                background-color: #EFF6FF !important;
                color: #1D4ED8 !important;
                border: 1px solid #DBEAFE;
                padding: 0.1rem 0.35rem;
                border-radius: 6px;
            }

            /* Markdown Tables in Light Mode */
            [data-testid="stMarkdownContainer"] table {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-collapse: collapse;
                border: 1px solid #CBD5E1 !important;
                border-radius: 8px;
                overflow: hidden;
            }
            [data-testid="stMarkdownContainer"] th {
                background-color: #F1F5F9 !important;
                color: #0F172A !important;
                border: 1px solid #CBD5E1 !important;
                font-weight: 700 !important;
            }
            [data-testid="stMarkdownContainer"] td {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #E2E8F0 !important;
            }

            /* Metrics */
            [data-testid="stMetricLabel"] p,
            [data-testid="stMetricValue"] > div {
                color: #0F172A !important;
            }
            [data-testid="stMetricLabel"] p {
                color: #475569 !important;
                font-weight: 600 !important;
            }

            /* Secondary Buttons (Quick Actions, Downloads, Theme Inactive) */
            .stButton > button[kind="secondary"],
            .stDownloadButton > button {
                background-color: #FFFFFF !important;
                color: #1E293B !important;
                border: 1px solid #CBD5E1 !important;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important;
            }
            .stButton > button[kind="secondary"]:hover,
            .stDownloadButton > button:hover {
                background-color: #EFF6FF !important;
                border-color: #3B82F6 !important;
                color: #1D4ED8 !important;
            }
            .stButton > button[kind="secondary"] p,
            .stButton > button[kind="secondary"] span,
            .stDownloadButton > button p {
                color: inherit !important;
            }

            /* Expanders & All Inner Containers */
            [data-testid="stExpander"],
            [data-testid="stExpander"] > details,
            [data-testid="stExpander"] details > summary,
            [data-testid="stExpanderDetails"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-color: #E2E8F0 !important;
            }
            [data-testid="stExpander"] {
                border: 1px solid #E2E8F0 !important;
                border-radius: 12px !important;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
                overflow: hidden;
            }
            [data-testid="stExpander"] summary:hover {
                background-color: #F8FAFC !important;
            }
            [data-testid="stExpander"] summary,
            [data-testid="stExpander"] summary p,
            [data-testid="stExpander"] summary svg {
                color: #0F172A !important;
                fill: #0F172A !important;
            }

            /* Tabs */
            [data-baseweb="tab-list"] {
                background-color: #E2E8F0 !important;
                border-radius: 10px;
                padding: 0.25rem;
                gap: 0.25rem;
            }
            [data-baseweb="tab"] {
                color: #475569 !important;
                background-color: transparent !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }
            [data-baseweb="tab"][aria-selected="true"] {
                background-color: #FFFFFF !important;
                color: #1D4ED8 !important;
                box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
            }
            [data-baseweb="tab"] p {
                color: inherit !important;
            }

            /* Inputs, Selectboxes, Multiselects, Popovers */
            [data-baseweb="select"] > div,
            [data-baseweb="base-input"],
            [data-baseweb="base-input"] > div,
            [data-baseweb="input"] > div,
            .stTextInput input,
            .stTextArea textarea {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-color: #CBD5E1 !important;
            }
            [data-baseweb="base-input"] button,
            [data-baseweb="base-input"] svg,
            [data-baseweb="select"] svg {
                color: #475569 !important;
                fill: #475569 !important;
            }
            [data-baseweb="popover"],
            [data-baseweb="popover"] > div,
            [data-baseweb="menu"],
            ul[role="listbox"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border: 1px solid #E2E8F0 !important;
            }
            ul[role="listbox"] li,
            ul[role="listbox"] li span {
                color: #0F172A !important;
                background-color: transparent !important;
            }
            ul[role="listbox"] li:hover {
                background-color: #EFF6FF !important;
            }
            [data-baseweb="tag"] {
                background-color: #DBEAFE !important;
                color: #1E40AF !important;
            }

            /* File Uploader Dropzone & Uploaded File Rows */
            [data-testid="stFileUploader"],
            [data-testid="stFileUploader"] > div,
            [data-testid="stFileUploader"] section,
            [data-testid="stFileUploaderDropzone"] {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
            }
            [data-testid="stFileUploaderDropzone"],
            [data-testid="stFileUploader"] section {
                border: 2px dashed #93C5FD !important;
                border-radius: 14px !important;
            }
            [data-testid="stFileUploaderDropzone"]:hover,
            [data-testid="stFileUploader"] section:hover {
                background-color: #EFF6FF !important;
                border-color: #2563EB !important;
            }
            [data-testid="stFileUploaderDropzone"] span,
            [data-testid="stFileUploaderDropzone"] small,
            [data-testid="stFileUploader"] section span,
            [data-testid="stFileUploader"] section small,
            [data-testid="stFileUploaderDropzone"] svg,
            [data-testid="stFileUploaderFile"] span,
            [data-testid="stFileUploaderFile"] small {
                color: #334155 !important;
                fill: #2563EB !important;
            }
            [data-testid="stFileUploaderDropzone"] button,
            [data-testid="stFileUploader"] section button {
                background-color: #EFF6FF !important;
                color: #1D4ED8 !important;
                border: 1px solid #BFDBFE !important;
            }

            /* Chat Messages & Chat Input (inner + outer wrappers) */
            [data-testid="stChatMessage"],
            [data-testid="stChatMessage"] > div {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
            }
            [data-testid="stChatMessage"] {
                border: 1px solid #E2E8F0 !important;
                border-radius: 14px !important;
                padding: 1rem 1.15rem !important;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                margin-bottom: 0.75rem;
            }
            [data-testid="stChatInput"],
            [data-testid="stChatInput"] > div,
            [data-testid="stChatInput"] > div > div,
            [data-testid="stChatInput"] form {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-color: #CBD5E1 !important;
            }
            [data-testid="stChatInput"] {
                border: 1px solid #CBD5E1 !important;
                border-radius: 14px !important;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
            }
            [data-testid="stChatInput"] textarea {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
            }
            [data-testid="stChatInput"] textarea::placeholder {
                color: #64748B !important;
            }
            [data-testid="stChatInput"] button,
            [data-testid="stChatInput"] svg {
                color: #2563EB !important;
                fill: #2563EB !important;
            }

            /* Alerts, Info/Warning/Success Boxes & Code Blocks */
            [data-testid="stAlert"],
            [data-testid="stAlertContainer"],
            [data-baseweb="notification"] {
                background-color: #FFFFFF !important;
                border: 1px solid #CBD5E1 !important;
                color: #0F172A !important;
                border-radius: 12px !important;
            }
            [data-testid="stAlert"] p,
            [data-testid="stAlertContainer"] p,
            [data-baseweb="notification"] p {
                color: #0F172A !important;
            }
            [data-testid="stCode"],
            [data-testid="stCode"] > div,
            [data-testid="stCode"] pre,
            .stCodeBlock,
            .stCodeBlock pre {
                background-color: #F1F5F9 !important;
                color: #0F172A !important;
                border-color: #E2E8F0 !important;
                border-radius: 10px !important;
            }
            [data-testid="stCode"] code,
            .stCodeBlock code {
                color: #0F172A !important;
                background: transparent !important;
                border: none !important;
            }

            /* DataFrame Glide Canvas Light-Mode Adaptation */
            [data-testid="stDataFrame"] {
                filter: invert(0.94) hue-rotate(180deg) brightness(1.03);
                border: 1px solid #CBD5E1;
                border-radius: 12px;
                overflow: hidden;
            }
        """
    else:
        vars_css = """
            --bg-app: #0B1120;
            --bg-sidebar: linear-gradient(180deg, #0B1120 0%, #0F172A 100%);
            --border-subtle: rgba(148, 163, 184, 0.18);
            --text-main: #F1F5F9;
            --text-muted: #94A3B8;
            --card-bg: rgba(30, 41, 59, 0.62);
            --card-bg-soft: rgba(15, 23, 42, 0.78);
            --hero-bg: radial-gradient(circle at top right, rgba(56, 189, 248, 0.22), transparent 45%),
                       linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #172554 100%);
            --hero-border: rgba(96, 165, 250, 0.28);
            --banner-bg: linear-gradient(90deg, rgba(30, 41, 59, 0.92) 0%, rgba(15, 23, 42, 0.95) 100%);
            --pandas-bg: linear-gradient(90deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.85) 100%);
            --pandas-text: #F8FAFC;
            --pandas-label: #6EE7B7;
            --cta-bg: radial-gradient(circle at left, rgba(59, 130, 246, 0.16), transparent 60%), rgba(30, 41, 59, 0.65);
            --nav-inactive-bg: rgba(30, 41, 59, 0.45);
            --nav-inactive-hover: rgba(59, 130, 246, 0.18);
            --nav-inactive-text: #E2E8F0;
            --shadow-card: 0 8px 22px rgba(2, 6, 23, 0.35);
        """
        mode_specific_css = ""

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {{
            {vars_css}
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        {mode_specific_css}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}

        /* Hero Banner (crisp white text on rich gradient in BOTH modes) */
        .hero-card {{
            position: relative;
            background: var(--hero-bg) !important;
            border: 1px solid var(--hero-border) !important;
            color: #F8FAFC !important;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            margin-bottom: 1.5rem;
            box-shadow: 0 14px 32px rgba(15, 23, 42, 0.18);
        }}
        .hero-card *, .hero-pill, .hero-title, .hero-sub {{
            color: #FFFFFF !important;
        }}
        .hero-pill {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.32);
            color: #E0F2FE !important;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            margin-bottom: 0.75rem;
        }}
        .hero-title {{
            margin: 0;
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .hero-sub {{
            margin: 0.55rem 0 0 0;
            font-size: 0.98rem;
            line-height: 1.55;
            color: #E2E8F0 !important;
            max-width: 820px;
        }}

        /* Page Sub-header Banner */
        .page-banner {{
            background: var(--banner-bg);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid #3B82F6;
            padding: 1.15rem 1.4rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: var(--shadow-card);
        }}
        .page-banner h2 {{
            margin: 0;
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--text-main) !important;
        }}
        .page-banner p {{
            margin: 0.3rem 0 0 0;
            font-size: 0.9rem;
            color: var(--text-muted) !important;
        }}

        /* Metric Cards */
        [data-testid="stMetric"] {{
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            border-top: 3px solid #3B82F6;
            padding: 1rem 1.15rem;
            border-radius: 14px;
            box-shadow: var(--shadow-card);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: rgba(59, 130, 246, 0.55);
        }}

        /* Feature / Architecture Cards */
        .feature-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            height: 100%;
            box-shadow: var(--shadow-card);
            transition: border-color 0.2s ease, transform 0.2s ease;
        }}
        .feature-card:hover {{
            border-color: rgba(59, 130, 246, 0.55);
            transform: translateY(-2px);
        }}
        .feature-icon {{
            font-size: 1.45rem;
            margin-bottom: 0.4rem;
        }}
        .feature-title {{
            font-weight: 700;
            font-size: 0.98rem;
            color: var(--text-main) !important;
            margin-bottom: 0.3rem;
        }}
        .feature-desc {{
            font-size: 0.84rem;
            color: var(--text-muted) !important;
            line-height: 1.45;
        }}

        /* Status & Provider Cards */
        .provider-card {{
            background: var(--card-bg-soft);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow-card);
        }}
        .provider-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted) !important;
            margin-bottom: 0.3rem;
        }}
        .provider-value {{
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--text-main) !important;
            word-break: break-word;
        }}

        /* Modality Badges */
        .mm-badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-right: 0.35rem;
        }}
        .badge-text {{ background: rgba(59, 130, 246, 0.16); color: {'#1D4ED8' if is_light else '#93C5FD'} !important; border: 1px solid rgba(59, 130, 246, 0.4); }}
        .badge-table {{ background: rgba(16, 185, 129, 0.16); color: {'#047857' if is_light else '#6EE7B7'} !important; border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-chart {{ background: rgba(168, 85, 247, 0.16); color: {'#7E22CE' if is_light else '#D8B4FE'} !important; border: 1px solid rgba(168, 85, 247, 0.4); }}
        .badge-image {{ background: rgba(245, 158, 11, 0.16); color: {'#B45309' if is_light else '#FCD34D'} !important; border: 1px solid rgba(245, 158, 11, 0.4); }}
        .badge-ocr {{ background: rgba(236, 72, 153, 0.16); color: {'#BE185D' if is_light else '#F9A8D4'} !important; border: 1px solid rgba(236, 72, 153, 0.4); }}

        /* Pandas Verified Banner */
        .pandas-box {{
            background: var(--pandas-bg);
            border: 1px solid rgba(16, 185, 129, 0.4);
            border-left: 4px solid #10B981;
            border-radius: 12px;
            padding: 0.85rem 1.1rem;
            margin: 0.65rem 0;
        }}
        .pandas-label {{
            font-size: 0.78rem;
            font-weight: 700;
            color: var(--pandas-label) !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .pandas-formula {{
            margin-top: 0.35rem;
            font-family: monospace;
            font-size: 0.88rem;
            color: var(--pandas-text) !important;
        }}

        /* Empty-State Onboarding Card */
        .cta-box {{
            background: var(--cta-bg);
            border: 1px dashed rgba(59, 130, 246, 0.45);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin: 1rem 0 1.25rem 0;
        }}
        .cta-box h3 {{
            color: var(--text-main) !important;
        }}
        .cta-box p {{
            color: var(--text-muted) !important;
        }}

        /* Sidebar polish & pill navigation */
        [data-testid="stSidebar"] {{
            background: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-subtle) !important;
        }}
        [data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.62rem 0.9rem !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            margin-bottom: 0.1rem !important;
            transition: all 0.16s ease !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background: var(--nav-inactive-bg) !important;
            color: var(--nav-inactive-text) !important;
            border: 1px solid var(--border-subtle) !important;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background: var(--nav-inactive-hover) !important;
            border-color: rgba(59, 130, 246, 0.5) !important;
            transform: translateX(3px);
        }}

        .sidebar-brand-card {{
            background: var(--hero-bg) !important;
            border: 1px solid var(--hero-border) !important;
            border-radius: 14px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.16);
        }}
        .sidebar-brand-card *, .sidebar-brand-title, .sidebar-brand-sub {{
            color: #FFFFFF !important;
        }}
        .sidebar-brand-title {{
            font-size: 1.18rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }}
        .sidebar-brand-sub {{
            font-size: 0.76rem;
            color: #E2E8F0 !important;
            margin-top: 0.18rem;
        }}
        .status-dot {{
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #10B981;
            border-radius: 50%;
            margin-right: 6px;
            box-shadow: 0 0 8px #10B981;
        }}

        /* Primary buttons (forced crisp white text in BOTH modes) */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563EB 0%, #0284C7 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
        }}
        .stButton > button[kind="primary"] p,
        .stButton > button[kind="primary"] span,
        .stButton > button[kind="primary"] div {{
            color: #FFFFFF !important;
        }}
        .stButton > button {{
            border-radius: 10px;
        }}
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
