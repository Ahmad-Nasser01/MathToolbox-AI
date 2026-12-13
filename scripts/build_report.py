"""Render docs/report.md to report.pdf (minimal Markdown subset) with reportlab.

Supports: # / ## headings, paragraphs, **bold**, *italic*, `code`, bullet and
numbered lists, and ![alt](path) images.  Uses matplotlib's bundled DejaVu Sans
so Unicode math symbols render on any OS.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import matplotlib
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "docs" / "report.md", ROOT / "report.pdf"

fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(fdir / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(fdir / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(fdir / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuMono", str(fdir / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique",
                              boldItalic="DejaVu-Bold")

body = ParagraphStyle("body", fontName="DejaVu", fontSize=9.6, leading=13.2, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=body, fontName="DejaVu-Bold", fontSize=15, leading=19, alignment=TA_CENTER,
                    spaceAfter=4)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, textColor="#555555", spaceAfter=10)
h2 = ParagraphStyle("h2", parent=body, fontName="DejaVu-Bold", fontSize=11.5, leading=15, spaceBefore=8,
                    spaceAfter=4, textColor="#1f3b73")


def inline(text: str) -> str:
    s = html.escape(text, quote=False)
    s = re.sub(r"`([^`]+)`", r'<font name="DejaVuMono" size="8.8">\1</font>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", s)
    return s


def build():
    story, para, items, ordered = [], [], [], False
    lines = SRC.read_text().splitlines()

    def flush():
        nonlocal para, items
        if para:
            story.append(Paragraph(inline(" ".join(para)), body))
            para = []
        if items:
            story.append(ListFlowable([ListItem(Paragraph(inline(i), body), leftIndent=12) for i in items],
                                      bulletType="1" if ordered else "bullet", start=1 if ordered else None,
                                      bulletFontName="DejaVu", bulletFontSize=8, leftIndent=14))
            items = []

    first_para_after_title = False
    for line in lines:
        st = line.strip()
        if not st:
            flush()
            continue
        if st.startswith("# "):
            flush()
            story.append(Paragraph(inline(st[2:]), h1))
            first_para_after_title = True
            continue
        if st.startswith("## "):
            flush()
            story.append(Paragraph(inline(st[3:]), h2))
            continue
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", st)
        if m:
            flush()
            p = (SRC.parent / m.group(2)).resolve()
            img = Image(str(p))
            w = 12.5 * cm
            img.drawHeight, img.drawWidth = img.drawHeight * w / img.drawWidth, w
            story += [img, Spacer(1, 4)]
            continue
        m = re.match(r"^(-|\d+\.)\s+(.*)", st)
        if m:
            if para:
                flush()
            ordered = m.group(1) != "-"
            items.append(m.group(2))
            continue
        if items and line.startswith("  "):
            items[-1] += " " + st
            continue
        if first_para_after_title:
            story.append(Paragraph(inline(st), sub))
            first_para_after_title = False
            continue
        para.append(st)
    flush()
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                            bottomMargin=1.7 * cm, title="MathToolbox-AI report")

    def footer(canvas, d):
        canvas.setFont("DejaVu", 8)
        canvas.drawCentredString(A4[0] / 2, 1 * cm, f"MathToolbox-AI · CS301 · page {d.page}")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
