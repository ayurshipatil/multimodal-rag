"""Generates realistic multi-page sample PDFs (text, tables, charts, scanned page) for testing and evaluation."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _make_bar_chart_png(out_path: Path) -> None:
    segments = ["Cloud", "Enterprise AI", "Hardware", "Services"]
    rev_2023 = [320, 145, 210, 125]
    rev_2024 = [440, 260, 195, 155]

    x = list(range(len(segments)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=180)
    b1 = ax.bar([i - width / 2 for i in x], rev_2023, width, label="2023 Revenue ($M)", color="#64748B")
    b2 = ax.bar([i + width / 2 for i in x], rev_2024, width, label="2024 Revenue ($M)", color="#2563EB")

    ax.set_title("Segment Revenue Comparison: 2023 vs 2024 ($ Millions)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Revenue ($ Millions)")
    ax.set_xticks(x)
    ax.set_xticklabels(segments)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, 520)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"${h}M", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _make_line_chart_png(out_path: Path) -> None:
    quarters = ["Q1 23", "Q2 23", "Q3 23", "Q4 23", "Q1 24", "Q2 24", "Q3 24", "Q4 24"]
    revenue = [185, 195, 205, 215, 235, 255, 270, 290]
    net_profit = [24, 27, 29, 32, 38, 43, 48, 55]

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=180)
    ax.plot(quarters, revenue, marker="o", linewidth=2.2, color="#1D4ED8", label="Quarterly Revenue ($M)")
    ax.plot(quarters, net_profit, marker="s", linewidth=2.2, color="#10B981", label="Net Profit ($M)")

    for idx, val in enumerate(revenue):
        ax.annotate(f"{val}", (quarters[idx], val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for idx, val in enumerate(net_profit):
        ax.annotate(f"{val}", (quarters[idx], val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    ax.set_title("Quarterly Revenue & Net Profit Trajectory (2023-2024)", fontsize=12, fontweight="bold")
    ax.set_ylabel("USD ($ Millions)")
    ax.set_ylim(0, 335)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _make_pie_chart_png(out_path: Path) -> None:
    regions = ["North America", "Europe", "Asia-Pacific", "Latin America"]
    shares = [48, 27, 19, 6]
    colors_list = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B"]

    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=180)
    ax.pie(shares, labels=[f"{r} ({s}%)" for r, s in zip(regions, shares)], colors=colors_list,
           autopct="%1.0f%%", startangle=140, textprops={"fontsize": 9})
    ax.set_title("2024 Revenue Share by Geographic Region", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _load_clean_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def _make_scanned_page_png(out_path: Path) -> None:
    """Create a synthetic scanned audit memo image (no PDF text layer)."""
    img = Image.new("RGB", (1200, 1550), color=(248, 247, 242))
    draw = ImageDraw.Draw(img)
    font_title = _load_clean_font(32)
    font_body = _load_clean_font(24)

    lines = [
        ("INTERNAL AUDIT CERTIFICATION MEMO (SCANNED COPY)", True),
        ("", False),
        ("Document Reference: ACME-AUD-2024-09", False),
        ("Audit Committee Chair: Dr. Elena Rostova", False),
        ("Audit Completion Date: February 14, 2025", False),
        ("", False),
        ("1. Key Audit Findings:", True),
        ("All 2024 consolidated financial statements for Acme Corp", False),
        ("were independently verified. Total R&D investment in 2024", False),
        ("was confirmed at $142 million, representing 13.5% of total", False),
        ("annual revenue ($1,050 million).", False),
        ("", False),
        ("2. Capital Reserve & Debt Covenant Status:", True),
        ("Cash and cash equivalents stood at $318 million on", False),
        ("December 31, 2024. Long-term debt remained at $110 million,", False),
        ("giving a net cash position of $208 million.", False),
        ("", False),
        ("3. Compliance Sign-off:", True),
        ("No material weaknesses were identified in automated", False),
        ("revenue recognition controls for Enterprise AI contracts.", False),
    ]
    y = 90
    for text, is_heading in lines:
        if text:
            draw.text((80, y), text, fill=(25, 25, 30), font=font_title if is_heading else font_body)
        y += 56 if is_heading else 46

    img.save(out_path, format="PNG")


def _make_retail_chart_png(out_path: Path) -> None:
    channels = ["Direct Web", "Mobile App", "Marketplace", "Retail Stores"]
    conv_rate = [3.8, 5.4, 2.9, 18.2]
    fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=180)
    bars = ax.bar(channels, conv_rate, color=["#3B82F6", "#8B5CF6", "#F59E0B", "#10B981"])
    ax.set_title("2024 Customer Conversion Rate by Channel (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_ylim(0, 22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h}%", (b.get_x() + b.get_width() / 2, h), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_sample_pdfs(samples_dir: Path) -> list[Path]:
    """Generate two rich sample PDFs for demonstrations, tests, and evaluation."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = samples_dir / "_tmp_assets"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bar_png = tmp_dir / "segment_bar.png"
    line_png = tmp_dir / "quarterly_line.png"
    pie_png = tmp_dir / "regional_pie.png"
    scan_png = tmp_dir / "scanned_memo.png"
    retail_png = tmp_dir / "retail_conv.png"

    _make_bar_chart_png(bar_png)
    _make_line_chart_png(line_png)
    _make_pie_chart_png(pie_png)
    _make_scanned_page_png(scan_png)
    _make_retail_chart_png(retail_png)

    styles = getSampleStyleSheet()
    tbl_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ])

    # -------------------------------------------------------------------------
    # Sample 1: Acme Corp 2024 Annual Financial Report (4 pages)
    # -------------------------------------------------------------------------
    acme_pdf = samples_dir / "acme_annual_financial_report_2024.pdf"
    doc = SimpleDocTemplate(str(acme_pdf), pagesize=letter, topMargin=42, bottomMargin=42)
    story = [
        Paragraph("Acme Corporation - 2024 Annual Financial Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "Executive Summary: In fiscal year 2024, Acme Corporation achieved record top-line growth "
            "driven by strong adoption of its Enterprise AI platform and Cloud infrastructure services. "
            "Chief Executive Officer Marcus Vance noted that disciplined operating leverage lifted net "
            "profit margin to 17.5%, up from 14.0% in 2023. Headcount expanded from 2,850 employees in "
            "2023 to 3,240 employees in 2024.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
        Paragraph("Table 1: Consolidated Annual Financial Summary (2021 - 2024)", styles["Heading2"]),
        Spacer(1, 6),
        Table(
            [
                ["Fiscal Year", "Revenue ($M)", "Operating Cost ($M)", "Net Profit ($M)", "Active Customers"],
                ["2021", "540", "475", "65", "1,850"],
                ["2022", "670", "580", "90", "2,420"],
                ["2023", "800", "688", "112", "3,150"],
                ["2024", "1050", "866", "184", "4,280"],
            ],
            colWidths=[1.1 * inch, 1.3 * inch, 1.5 * inch, 1.3 * inch, 1.3 * inch],
            style=tbl_style,
        ),
        Spacer(1, 14),
        Paragraph(
            "Total revenue grew from $800 million in 2023 to $1,050 million in 2024, while net profit "
            "rose from $112 million to $184 million over the same period.",
            styles["BodyText"],
        ),
        PageBreak(),
        # Page 2
        Paragraph("Segment Performance & Product Mix", styles["Heading1"]),
        Spacer(1, 6),
        Paragraph(
            "Enterprise AI was Acme's fastest-growing division in 2024, expanding rapidly as Fortune 500 "
            "clients deployed multimodal document intelligence pipelines. Hardware revenue declined slightly "
            "due to a planned transition from on-premise appliances to cloud subscriptions.",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        Paragraph("Table 2: Business Segment Revenue and Operating Margin", styles["Heading2"]),
        Spacer(1, 6),
        Table(
            [
                ["Segment", "2023 Revenue ($M)", "2024 Revenue ($M)", "2024 Profit ($M)", "Margin (%)"],
                ["Cloud", "320", "440", "92", "20.9%"],
                ["Enterprise AI", "145", "260", "62", "23.8%"],
                ["Hardware", "210", "195", "12", "6.2%"],
                ["Services", "125", "155", "18", "11.6%"],
            ],
            colWidths=[1.4 * inch, 1.4 * inch, 1.4 * inch, 1.3 * inch, 1.0 * inch],
            style=tbl_style,
        ),
        Spacer(1, 12),
        RLImage(str(bar_png), width=6.2 * inch, height=3.45 * inch),
        PageBreak(),
        # Page 3
        Paragraph("Quarterly Trajectory and Geographic Distribution", styles["Heading1"]),
        Spacer(1, 6),
        Paragraph(
            "Quarterly performance strengthened sequentially across all eight quarters of 2023 and 2024. "
            "North America remained the largest geographic market at 48% of total 2024 revenue, followed "
            "by Europe (27%), Asia-Pacific (19%), and Latin America (6%).",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        RLImage(str(line_png), width=6.1 * inch, height=3.2 * inch),
        Spacer(1, 10),
        RLImage(str(pie_png), width=4.9 * inch, height=3.2 * inch),
        PageBreak(),
        # Page 4: Scanned image-only page (no selectable PDF text)
        RLImage(str(scan_png), width=6.6 * inch, height=8.5 * inch),
    ]
    doc.build(story)

    # -------------------------------------------------------------------------
    # Sample 2: Global Retail Analytics Brief 2024 (2 pages)
    # -------------------------------------------------------------------------
    retail_pdf = samples_dir / "global_retail_metrics_2024.pdf"
    doc2 = SimpleDocTemplate(str(retail_pdf), pagesize=letter, topMargin=42, bottomMargin=42)
    story2 = [
        Paragraph("Global Retail Omnichannel Metrics - 2024", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            "Overview: Global Retail Partners processed 18.4 million orders across four commerce channels "
            "in 2024. Average Order Value (AOV) increased due to bundled loyalty promotions on Mobile App.",
            styles["BodyText"],
        ),
        Spacer(1, 10),
        Paragraph("Table 1: 2024 Channel Orders and Gross Merchandise Value (GMV)", styles["Heading2"]),
        Spacer(1, 6),
        Table(
            [
                ["Channel", "Orders (Millions)", "GMV ($M)", "Avg Order Value ($)", "Return Rate (%)"],
                ["Direct Web", "6.2", "496", "80", "7.5%"],
                ["Mobile App", "5.8", "522", "90", "5.2%"],
                ["Marketplace", "4.1", "287", "70", "9.8%"],
                ["Retail Stores", "2.3", "345", "150", "3.1%"],
            ],
            colWidths=[1.3 * inch, 1.3 * inch, 1.1 * inch, 1.5 * inch, 1.3 * inch],
            style=tbl_style,
        ),
        Spacer(1, 14),
        RLImage(str(retail_png), width=5.9 * inch, height=3.2 * inch),
    ]
    doc2.build(story2)

    return [acme_pdf, retail_pdf]
