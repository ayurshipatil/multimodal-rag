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
    )
    return fig


def inject_custom_css(theme: str = "dark") -> None:
    is_light = theme == "light"

    if is_light:
        vars_css = """
            --bg-app: #F1F5F9;
            --bg-sidebar: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            --border-subtle: rgba(15, 23, 42, 0.11);
            --text-main: #0F172A;
            --text-muted: #475569;
            --card-bg: #FFFFFF;
            --card-bg-soft: rgba(255, 255, 255, 0.92);
            --hero-bg: radial-gradient(circle at top right, rgba(37, 99, 235, 0.18), transparent 45%),
                       linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 55%, #0284C7 100%);
            --hero-border: rgba(37, 99, 235, 0.35);
            --banner-bg: linear-gradient(90deg, #FFFFFF 0%, #F8FAFC 100%);
            --pandas-bg: linear-gradient(90deg, rgba(16, 185, 129, 0.12) 0%, #FFFFFF 100%);
            --pandas-text: #064E3B;
            --pandas-label: #047857;
            --cta-bg: radial-gradient(circle at left, rgba(59, 130, 246, 0.10), transparent 60%), #FFFFFF;
            --nav-inactive-bg: #F8FAFC;
            --nav-inactive-hover: #EFF6FF;
            --nav-inactive-text: #1E293B;
            --shadow-card: 0 6px 18px rgba(15, 23, 42, 0.06);
        """
        extra_light_overrides = """
            .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
                background-color: var(--bg-app) !important;
                color: var(--text-main) !important;
            }
            [data-testid="stMarkdownContainer"], p, span, label, h1, h2, h3, h4, h5, h6 {
                color: var(--text-main);
            }
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
                color: var(--text-main) !important;
            }
            .stSelectbox > div > div, .stTextInput > div > div > input, .stMultiSelect > div > div {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
                border-color: rgba(15, 23, 42, 0.16) !important;
            }
            [data-testid="stExpander"] {
                background-color: #FFFFFF !important;
                border: 1px solid rgba(15, 23, 42, 0.1) !important;
                border-radius: 12px !important;
            }
            [data-testid="stChatInput"] textarea {
                background-color: #FFFFFF !important;
                color: #0F172A !important;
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
        extra_light_overrides = ""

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

        {extra_light_overrides}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}

        /* Hero Banner (always rich dark-blue gradient with crisp white text) */
        .hero-card {{
            position: relative;
            background: var(--hero-bg);
            border: 1px solid var(--hero-border);
            color: #F8FAFC !important;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            margin-bottom: 1.5rem;
            box-shadow: 0 16px 36px rgba(2, 6, 23, 0.25);
        }}
        .hero-pill {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.15);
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
            color: #FFFFFF !important;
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
        .badge-text {{ background: rgba(59, 130, 246, 0.16); color: #2563EB !important; border: 1px solid rgba(59, 130, 246, 0.4); }}
        .badge-table {{ background: rgba(16, 185, 129, 0.16); color: #059669 !important; border: 1px solid rgba(16, 185, 129, 0.4); }}
        .badge-chart {{ background: rgba(168, 85, 247, 0.16); color: #9333EA !important; border: 1px solid rgba(168, 85, 247, 0.4); }}
        .badge-image {{ background: rgba(245, 158, 11, 0.16); color: #D97706 !important; border: 1px solid rgba(245, 158, 11, 0.4); }}
        .badge-ocr {{ background: rgba(236, 72, 153, 0.16); color: #DB2777 !important; border: 1px solid rgba(236, 72, 153, 0.4); }}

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
            border-right: 1px solid var(--border-subtle);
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
            background: var(--hero-bg);
            border: 1px solid var(--hero-border);
            border-radius: 14px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.22);
        }}
        .sidebar-brand-title {{
            font-size: 1.18rem;
            font-weight: 800;
            color: #FFFFFF !important;
            letter-spacing: -0.02em;
        }}
        .sidebar-brand-sub {{
            font-size: 0.76rem;
            color: #CBD5E1 !important;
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

        /* Primary buttons */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563EB 0%, #0284C7 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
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
