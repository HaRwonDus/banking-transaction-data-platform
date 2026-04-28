from __future__ import annotations

from typing import Any


RISK_RULES = {
    "EXACT_MATCH": (5, "low"),
    "PARTIAL_MATCH": (45, "medium"),
    "MISSING_IN_BANK": (90, "high"),
    "MISSING_IN_LEDGER": (90, "high"),
    "AMOUNT_MISMATCH": (88, "high"),
    "DATE_MISMATCH": (45, "medium"),
    "COUNTERPARTY_MISMATCH": (55, "medium"),
    "DESCRIPTION_MISMATCH": (30, "low"),
    "DUPLICATE": (92, "high"),
    "LOW_CONFIDENCE_MATCH": (80, "high"),
}


def calculate_risk(result: dict[str, Any]) -> dict[str, Any]:
    discrepancy_type = result.get("discrepancy_type", "LOW_CONFIDENCE_MATCH")
    risk_score, risk_level = RISK_RULES.get(discrepancy_type, (75, "high"))
    anomaly_score = float(result.get("anomaly_score", 0.0))

    if anomaly_score >= 0.65:
        risk_score = min(100, risk_score + 15)
    elif anomaly_score >= 0.45:
        risk_score = min(100, risk_score + 8)

    risk_level = _resolve_risk_level(risk_score)

    enriched_result = dict(result)
    enriched_result["risk_score"] = risk_score
    enriched_result["risk_level"] = risk_level
    return enriched_result


def _resolve_risk_level(risk_score: int) -> str:
    if risk_score >= 70:
        return "high"
    if risk_score >= 35:
        return "medium"
    return "low"
