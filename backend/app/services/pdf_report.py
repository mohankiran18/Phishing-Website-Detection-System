from __future__ import annotations

import io
import re
import unicodedata
from datetime import datetime, timezone
from html import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle
from urllib.parse import urlsplit

DISCLAIMER = (
    "This report evaluates URL characteristics using the configured machine-learning model and AI-generated interpretation. "
    "It does not guarantee that a website is safe or malicious. Predictions may be incorrect. "
    "Avoid entering credentials or sensitive information on suspicious websites."
)
PROJECT_TITLE = "Hybrid AI-Based Framework for Real-Time Phishing URL Detection Using Machine Learning and Transformer-Based Semantic Analysis"
NAVY = colors.HexColor("#10263F")
TEAL = colors.HexColor("#168C85")
RED = colors.HexColor("#B93832")
GREEN = colors.HexColor("#237A56")
INK = colors.HexColor("#24364B")
MUTED = colors.HexColor("#617286")
LIGHT = colors.HexColor("#EEF3F7")


def safe_pdf_text(value) -> str:
    raw = str(value or "")
    raw = "".join(char if char in "\n\t" or ord(char) >= 32 else " " for char in raw)
    text = unicodedata.normalize("NFKD", raw)
    return text.encode("latin-1", "replace").decode("latin-1")


def safe_report_url(url: str) -> str:
    parts = urlsplit(url if "://" in url else "//" + url)
    host = parts.hostname or "[URL omitted]"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        port = ""
    scheme = parts.scheme if parts.scheme in ("http", "https") else "https"
    path = parts.path[:4096]
    query_keys = []
    for pair in parts.query.split("&")[:20]:
        key = pair.split("=", 1)[0][:60]
        if key:
            query_keys.append(f"{key}=[redacted]")
    query = "&".join(query_keys)
    return f"{scheme}://{host}{port}{path}" + (f"?{query}" if query else "")


def _paragraph(text, style, max_chars=8000):
    value = safe_pdf_text(text)[:max_chars]
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", value)
    value = re.sub(r"<(script|style)\b[^>]*>.*?</\1\s*>", "", value, flags=re.IGNORECASE | re.DOTALL)
    value = re.sub(r"<[^>]{1,300}>", "", value)
    value = value.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    # Strip lightweight Markdown/HTML and escape all remaining model-generated text.
    return Paragraph(escape(value).replace("\n", "<br/>"), style)


def _on_page(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(NAVY)
    canvas.rect(0, height - 13 * mm, width, 13 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(18 * mm, height - 8.5 * mm, "PHISHING URL SECURITY ANALYSIS")
    canvas.setStrokeColor(colors.HexColor("#DCE4EA"))
    canvas.line(18 * mm, 15 * mm, width - 18 * mm, 15 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(18 * mm, 10 * mm, "URL-only assessment | Not a safety guarantee")
    canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(report_id: str, scan: dict, ai_content, ai_status: str, generated_at: datetime | None = None) -> bytes:
    generated_at = generated_at or datetime.now(timezone.utc)
    stream = io.BytesIO()
    doc = BaseDocTemplate(stream, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                          topMargin=20 * mm, bottomMargin=21 * mm, title="Phishing URL Security Analysis",
                          author="Phishing Detection Research System", subject="URL-only phishing classification report")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main", leftPadding=0, rightPadding=0, topPadding=2 * mm, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="report", frames=frame, onPage=_on_page)])
    styles = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=NAVY, alignment=TA_LEFT, spaceAfter=7 * mm)
    h1 = ParagraphStyle("Section", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=2 * mm, spaceAfter=4 * mm)
    h2 = ParagraphStyle("Subsection", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=TEAL, spaceBefore=3 * mm, spaceAfter=2 * mm)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=9, leading=13, textColor=INK, spaceAfter=2.5 * mm, wordWrap="CJK")
    small = ParagraphStyle("Small", parent=body, fontSize=7.5, leading=10, textColor=MUTED, wordWrap="CJK")
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=11, firstLineIndent=-8, bulletIndent=0, spaceAfter=1.5 * mm)
    center = ParagraphStyle("Center", parent=title, alignment=TA_CENTER)
    is_bad = scan["prediction"] == "phishing"
    accent = RED if is_bad else GREEN
    label = "PHISHING" if is_bad else "LEGITIMATE"
    risk = str(scan.get("risk_level", "unknown")).upper()
    shown_url = safe_report_url(scan["input_url"])
    created = generated_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    score = float(scan.get("decision_score", 0.0))
    chars = scan.get("characteristics", {})
    content = []

    # Page 1: cover and classification.
    content += [Spacer(1, 12 * mm), _paragraph(PROJECT_TITLE, ParagraphStyle("ProjectTitle", parent=body, alignment=TA_CENTER, fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=NAVY)),
                Spacer(1, 7 * mm), _paragraph("AI-POWERED PHISHING URL ANALYSIS REPORT", center),
                _paragraph("Hybrid machine learning and transformer feature analysis", ParagraphStyle("CoverSub", parent=body, alignment=TA_CENTER, fontSize=11, textColor=MUTED)),
                Spacer(1, 12 * mm)]
    cover_warning = "WARNING: the primary model classified this URL as phishing. Do not enter credentials or payment information." if is_bad else "The model did not flag this URL; that does not guarantee safety."
    card_data = [[_paragraph("PRIMARY MODEL CLASSIFICATION", small)], [_paragraph(label, ParagraphStyle("Label", parent=center, fontSize=22, leading=27, textColor=accent))], [_paragraph(f"Risk classification: {safe_pdf_text(risk)}", body)], [_paragraph(cover_warning, body)], [_paragraph(f"Raw SVM margin: {score:.4f} (not a probability)", small)]]
    card = Table(card_data, colWidths=[doc.width - 12 * mm], hAlign="LEFT")
    card.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F5F8FA")), ("BOX", (0, 0), (-1, -1), 1, accent), ("LEFTPADDING", (0, 0), (-1, -1), 8 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 8 * mm), ("TOPPADDING", (0, 0), (-1, -1), 4 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 4 * mm)]))
    content += [card, Spacer(1, 9 * mm), _paragraph("Analyzed URL (credentials and query values redacted)", h2)]
    # Wrap unbroken strings safely and expose only an http(s) clickable destination.
    url_para = _paragraph(shown_url, body, max_chars=6000)
    content += [url_para, _paragraph("The URL is shown as non-clickable text to prevent accidental navigation.", small)]
    metadata = [["Report ID", report_id], ["Generated", created], ["Model", scan.get("model_version", "unknown")],
                ["Gemini model", scan.get("ai_model", "Not configured")],
                ["AI explanation", "Gemini-generated" if ai_status == "generated" else "Unavailable; ML analysis retained"]]
    table = Table([[ _paragraph(k, small), _paragraph(v, body)] for k, v in metadata], colWidths=[38 * mm, doc.width - 38 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), LIGHT), ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#DCE4EA")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm), ("TOPPADDING", (0, 0), (-1, -1), 2.2 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2 * mm)]))
    content += [Spacer(1, 6 * mm), table, Spacer(1, 8 * mm), _paragraph("Important: this is a URL-only prediction. It does not verify the live website.", small), PageBreak()]

    # Page 2: executive, ML, indicators and structural signals.
    content += [_paragraph("Executive and model analysis", h1), _paragraph(ai_content.executive_summary, body),
                _paragraph("Primary ML finding", h2), _paragraph(f"Prediction: {label}", body),
                _paragraph(ai_content.prediction_explanation, body),
                _paragraph(ai_content.confidence_explanation, body),
                _paragraph(f"Raw LinearSVC decision score: {score:.6f}; margin magnitude: {abs(score):.6f}. Both are uncalibrated margins, not probabilities. Separate heuristic risk score: {scan.get('risk_score', 0)}/100 ({risk}).", body),
                _paragraph("Suspicious indicators", h2)]
    for item in ai_content.suspicious_indicators:
        content.append(_paragraph(f"- {item}", bullet, 1200))
    content += [_paragraph("URL structural characteristics", h2)]
    rows = [[_paragraph("Feature", small), _paragraph("Observed value", small)]]
    for key in sorted(chars)[:24]:
        rows.append([_paragraph(key.replace("_", " "), small), _paragraph(str(chars[key]), body)])
    feature_table = Table(rows, colWidths=[doc.width * .57, doc.width * .43], repeatRows=1)
    feature_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#DCE4EA")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2 * mm), ("RIGHTPADDING", (0, 0), (-1, -1), 2 * mm)]))
    content += [feature_table, Spacer(1, 3 * mm), _paragraph("The classifier's signed score is an uncalibrated margin. Risk points are a separate heuristic and are not a probability.", small), PageBreak()]

    # Page 3: AI interpretation and advice.
    content += [_paragraph("AI-generated interpretation", h1)]
    content += [_paragraph("Gemini analysis" if ai_status == "generated" else "Gemini explanation unavailable", small),
                _paragraph(ai_content.technical_analysis, body), _paragraph("Risk assessment", h2), _paragraph(ai_content.risk_assessment, body),
                _paragraph("Gemini security recommendations" if ai_status == "generated" else "Available model recommendation (AI unavailable)", h2)]
    for item in ai_content.security_recommendations:
        content.append(_paragraph(f"- {item}", bullet, 1800))
    content += [_paragraph("Conclusion", h2), _paragraph(ai_content.concise_conclusion, body),
                _paragraph("What to do next", h2), _paragraph(scan.get("recommendation", "Verify the destination using a trusted channel."), body),
                _paragraph("Gemini provides interpretation only. It cannot change the primary model's classification and did not independently verify the website.", small), PageBreak()]

    # Page 4: technical trace and limitations.
    content += [_paragraph("Technical details and limitations", h1),
                _paragraph(f"Report ID: {report_id} | Generated: {created}", body),
                _paragraph(f"Primary classifier: {scan.get('model_version', 'unknown')} hybrid URL model", body),
                _paragraph(f"Decision class: {label}; raw decision score: {score:.6f}; score is not a probability.", body),
                _paragraph(f"Analysis pipeline time reported by model service: {float(scan.get('processing_ms', 0.0)):.2f} ms. Gemini status: {ai_status}.", body),
                _paragraph("Technical analysis", h2), _paragraph(ai_content.technical_analysis, body),
                _paragraph("Limitations", h2)]
    for item in ai_content.limitations:
        content.append(_paragraph(f"- {item}", bullet, 1500))
    content += [_paragraph("Disclaimer", h2), _paragraph(DISCLAIMER, body), _paragraph("No DNS, WHOIS, SSL certificate, page-content, redirect, domain-reputation, or external threat-intelligence lookup was performed.", small)]
    doc.build(content)
    return stream.getvalue()
