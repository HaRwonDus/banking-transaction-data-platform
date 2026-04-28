from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import settings


def generate_pdf_report(
    results: list[dict[str, Any]],
    output_path: str | Path | None = None,
) -> Path:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ModuleNotFoundError as exc:
        raise RuntimeError("PDF report generation requires the reportlab package.") from exc

    settings.reports_data_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(output_path) if output_path else settings.reports_data_dir / _default_report_name()

    document = SimpleDocTemplate(str(report_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("AI Reconciliation Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(
            f"Generated at {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph(_build_summary_line(results), styles["Normal"]),
        Spacer(1, 16),
        _build_results_table(results, Table, TableStyle, colors),
    ]
    document.build(story)
    return report_path


def _build_summary_line(results: list[dict[str, Any]]) -> str:
    total = len(results)
    matched = sum(1 for result in results if result.get("status") == "matched")
    partial = sum(1 for result in results if result.get("status") == "partial_match")
    unmatched = sum(1 for result in results if result.get("status") == "unmatched")
    high_risk = sum(1 for result in results if result.get("risk_level") == "high")
    suspicious = sum(1 for result in results if result.get("is_suspicious"))

    return (
        f"Total: {total} | Matched: {matched} | Partial: {partial} | Unmatched: {unmatched} "
        f"| High risk: {high_risk} | Suspicious: {suspicious}"
    )


def _build_results_table(results: list[dict[str, Any]], table_cls, table_style_cls, colors_module):
    headers = [
        "Bank Txn",
        "Ledger Txn",
        "Status",
        "Confidence",
        "Discrepancy",
        "Risk",
        "Suspicious",
    ]
    rows = [headers]

    for result in results[:30]:
        rows.append(
            [
                str(result.get("bank_txn_id") or "-"),
                str(result.get("ledger_txn_id") or "-"),
                str(result.get("status") or "-"),
                f"{float(result.get('confidence', 0.0)):.2f}",
                str(result.get("discrepancy_type") or "-"),
                f"{result.get('risk_level', '-')}/{int(result.get('risk_score', 0))}",
                "yes" if result.get("is_suspicious") else "no",
            ]
        )

    table = table_cls(rows, repeatRows=1)
    table.setStyle(
        table_style_cls(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors_module.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors_module.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors_module.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 1), (-1, -1), colors_module.HexColor("#F8FAFC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return table


def _default_report_name() -> str:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"reconciliation_report_{timestamp}.pdf"
