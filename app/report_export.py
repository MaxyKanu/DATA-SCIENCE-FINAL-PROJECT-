"""Create a polished, printable PDF summary of the dashboard evidence."""

from datetime import date
from io import BytesIO
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


INK = colors.HexColor("#18383A")
TEAL = colors.HexColor("#176B67")
MINT = colors.HexColor("#E5F3EA")
PALE = colors.HexColor("#F3F6F3")
MUTED = colors.HexColor("#5D6E6B")
LINE = colors.HexColor("#D7E3DB")


def _page_chrome(canvas, doc):
    """Apply matching header/footer and page numbering to each PDF page."""
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(INK)
    canvas.rect(0, height - 13 * mm, width, 13 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(18 * mm, height - 8.3 * mm, "FINDEX SIERRA LEONE  /  RESEARCH DASHBOARD")
    canvas.setStrokeColor(LINE)
    canvas.line(18 * mm, 16 * mm, width - 18 * mm, 16 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(18 * mm, 10.5 * mm, "Global Findex 2024 · adults aged 15 or older")
    canvas.drawRightString(width - 18 * mm, 10.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _table(rows, widths, header=True, font_size=8.5):
    """Format tabular evidence with a high-contrast, accessible header."""
    wrapped_rows = []
    for row_index, row in enumerate(rows):
        style = ParagraphStyle(
            f"table_{row_index}",
            fontName="Helvetica-Bold" if header and row_index == 0 else "Helvetica",
            fontSize=font_size,
            leading=font_size + 2,
            textColor=colors.white if header and row_index == 0 else INK,
        )
        wrapped_rows.append([Paragraph(str(value), style) for value in row])
    table = Table(wrapped_rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ])
    table.setStyle(TableStyle(commands))
    return table


def build_project_report(data, findings, coverage, outputs_dir: Path) -> bytes:
    """Build the full-sample project report PDF and return its bytes."""
    buffer = BytesIO()
    doc = BaseDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=21 * mm,
        bottomMargin=22 * mm,
        title="Digital Financial Capability and Savings Choices in Sierra Leone",
        author="Findex Sierra Leone Research Dashboard",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame, onPage=_page_chrome)])

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=23, leading=28, textColor=INK, alignment=TA_LEFT, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], fontSize=10.5, leading=15,
        textColor=MUTED, spaceAfter=13,
    ))
    styles.add(ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=13, leading=17, textColor=TEAL, spaceBefore=12, spaceAfter=6,
        keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        "ReportBody", parent=styles["BodyText"], fontSize=9.2, leading=14,
        textColor=INK, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "Callout", parent=styles["BodyText"], fontSize=9.2, leading=14,
        textColor=INK, backColor=MINT, borderColor=TEAL, borderWidth=0.5,
        borderPadding=9, spaceBefore=4, spaceAfter=10,
    ))
    styles.add(ParagraphStyle(
        "SmallNote", parent=styles["Normal"], fontSize=8.1, leading=11,
        textColor=MUTED, spaceAfter=5,
    ))
    story = []
    story.append(Spacer(1, 7 * mm))
    story.append(Paragraph("Digital Financial Capability and Savings Choices in Sierra Leone", styles["ReportTitle"]))
    story.append(Paragraph(
        f"Project findings and methods · Global Findex 2024 · {len(data):,} survey respondents · "
        f"Report generated {date.today().strftime('%d %B %Y')}",
        styles["ReportSubtitle"],
    ))
    story.append(Paragraph(
        "This report summarizes the dashboard's descriptive findings, historical context, prediction evaluation, "
        "calculation approach and limits. Percentages use the survey weights and are calculated within each "
        "question's available Yes/No response group.", styles["Callout"],
    ))

    story.append(Paragraph("Project overview", styles["SectionHeading"]))
    story.append(Paragraph(
        "The project examines how adults in Sierra Leone reported saving, selected phone and digital-safety "
        "experiences, barriers to mobile-money account ownership, and financial resilience. It uses the 2024 "
        "Global Findex individual survey for respondent-level comparisons and published national estimates "
        "for historical account ownership.", styles["ReportBody"],
    ))

    story.append(Paragraph("Findings from the full 2024 sample", styles["SectionHeading"]))
    finding_rows = [["Measure", "Weighted Yes", "Available answers", "Yes answers"]]
    for row in findings.itertuples(index=False):
        value = row.weighted_yes_percent
        finding_rows.append([
            row.label,
            "Unavailable" if pd.isna(value) else f"{value:.1f}%",
            f"{int(row.answered_n):,}",
            f"{int(row.yes_n):,}",
        ])
    story.append(_table(finding_rows, [70 * mm, 28 * mm, 34 * mm, 30 * mm]))
    story.append(Paragraph(
        "The available-answer count differs by question because of survey routing, missing answers and "
        "unknown/refused responses. One respondent may report more than one saving method.", styles["SmallNote"],
    ))

    story.append(Paragraph("Calculation and data preparation", styles["SectionHeading"]))
    story.append(Paragraph(
        "For each binary indicator, the weighted Yes percentage is 100 × the sum of survey weights for Yes "
        "answers divided by the sum of weights for substantive Yes and No answers. Unknown, refused and blank "
        "responses are not included in that indicator's denominator. Counts are unweighted respondent counts; "
        "the percentages are weighted estimates. A blank may reflect questionnaire routing.", styles["ReportBody"],
    ))

    story.append(Paragraph("Response coverage", styles["SectionHeading"]))
    coverage_rows = [["Measure", "Available", "Blank", "Unknown", "Refused"]]
    for _, row in coverage.iterrows():
        unknown_count = row.get("Don't know", row.get("Unknown", 0))
        coverage_rows.append([
            row.get("label", row.get("indicator", "")),
            f"{int(row.get('Answered', row.get('answered_n', 0))):,}",
            f"{int(row.get('Blank', row.get('blank_n', 0))):,}",
            f"{int(unknown_count):,}",
            f"{int(row.get('Refused', row.get('refused_n', 0))):,}",
        ])
    story.append(_table(coverage_rows, [78 * mm, 23 * mm, 23 * mm, 25 * mm, 23 * mm], font_size=7.8))
    story.append(Paragraph(
        "Coverage counts describe the full sample. Available means a substantive Yes or No answer.",
        styles["SmallNote"],
    ))

    historical_path = outputs_dir / "tables" / "historical_inclusion.csv"
    if historical_path.exists():
        history = pd.read_csv(historical_path)
        story.append(Paragraph("Historical financial inclusion", styles["SectionHeading"]))
        history_rows = [["Survey year", "Any account", "Financial institution", "Mobile money"]]
        for row in history.itertuples(index=False):
            values = [row.any_account_pct, row.financial_institution_account_pct, row.mobile_money_account_pct]
            history_rows.append([
                str(int(row.year)),
                *("Unavailable" if pd.isna(value) else f"{value:.1f}%" for value in values),
            ])
        story.append(_table(history_rows, [30 * mm, 38 * mm, 48 * mm, 40 * mm]))
        story.append(Paragraph(
            "These are published national survey-year observations, not interpolated values or a future forecast. "
            "Mobile-money ownership is unavailable for 2011 in this series.", styles["SmallNote"],
        ))

    story.append(Paragraph("Prediction and evaluation", styles["SectionHeading"]))
    model_rows = [["Outcome", "Train / test", "Accuracy", "ROC AUC", "Evaluation context"]]
    mobile_metrics_path = outputs_dir / "tables" / "model_capability_comparison.csv"
    if mobile_metrics_path.exists():
        mobile_metrics = pd.read_csv(mobile_metrics_path)
        mobile_row = mobile_metrics.loc[
            mobile_metrics["model"].eq("Demographics plus digital indicators")
            & mobile_metrics["evaluation"].eq("Unweighted")
        ]
        baseline_row = mobile_metrics.loc[
            mobile_metrics["model"].eq("Majority baseline")
            & mobile_metrics["evaluation"].eq("Unweighted")
        ]
        if not mobile_row.empty:
            item = mobile_row.iloc[0]
            baseline_accuracy = float(baseline_row.iloc[0]["accuracy"]) if not baseline_row.empty else float("nan")
            model_rows.append([
                "Mobile-money saving",
                f"{int(item['training_n']):,} / {int(item['test_n']):,}",
                f"{item['accuracy']:.1%}",
                f"{item['roc_auc']:.3f}",
                f"Majority baseline: {baseline_accuracy:.1%}.",
            ])
    extra_models_path = outputs_dir / "models" / "additional_savings.json"
    if extra_models_path.exists():
        additional = json.loads(extra_models_path.read_text(encoding="utf-8"))
        extras = [
            ("bank_saving", "Financial-institution saving", "Accuracy matches majority baseline; only 16 holdout Yes answers."),
            ("group_or_person_saving", "Group/person saving", "Accuracy matches majority baseline; ranking is close to chance."),
        ]
        for key, label, context in extras:
            item = additional.get(key)
            if item:
                model_rows.append([
                    label,
                    f"{int(item['training']):,} / {int(item['tested']):,}",
                    f"{float(item['accuracy']):.1%}",
                    f"{float(item['auc']):.3f}",
                    context,
                ])
    story.append(_table(model_rows, [36 * mm, 25 * mm, 23 * mm, 20 * mm, 70 * mm], font_size=7.6))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "The dashboard provides profile-based logistic-regression estimates for the supported savings methods. "
        "Accuracy alone can mislead on imbalanced outcomes. The models have no independent external validation "
        "or probability-calibration assessment. Estimates describe reported 2024 survey responses, not an "
        "individual's future behaviour or the effect of an intervention.", styles["ReportBody"],
    ))

    story.append(Paragraph("Limitations", styles["SectionHeading"]))
    limits = [
        "The survey measures selected phone experiences and safety practices, not a comprehensive digital financial literacy score.",
        "The dataset does not directly measure saving cash at home, and equivalent account-barrier fields for other savings methods are unavailable.",
        "Respondents have different available-answer groups; survey routing and missing, unknown or refused answers affect sample sizes.",
        "Small subgroups can produce unstable estimates. The dashboard does not calculate design-based confidence intervals.",
        "The 2024 respondent data support descriptive associations, not causal conclusions. Historical estimates are observed survey-year snapshots and do not support forecasting between or beyond survey years.",
        "Predictive estimates are exploratory, based on held-out samples from the same survey, and lack external validation and calibration assessment.",
    ]
    for item in limits:
        story.append(Paragraph(f"• {item}", styles["ReportBody"]))

    story.append(Paragraph("Sources", styles["SectionHeading"]))
    source_lines = [
        "World Bank. Sierra Leone Global Findex microdata and questionnaire (2024 survey; released 2025). https://microdata.worldbank.org/catalog/7973",
        "World Bank. Global Findex historical country data. https://www.worldbank.org/en/publication/globalfindex/download-data",
        "UNCDF. National Digital and Financial Literacy Baseline Survey, Sierra Leone. https://www.uncdf.org/article/8994/national-digital-financial-literacy-baseline-survey-sierra-leone",
    ]
    for item in source_lines:
        story.append(Paragraph(f"• {item}", styles["SmallNote"]))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "UNCDF is cited for external context only. Its respondents and literacy scores are not merged with the Global Findex records.",
        styles["SmallNote"],
    ))

    doc.build(story)
    return buffer.getvalue()
