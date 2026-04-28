from __future__ import annotations

from typing import Any


def generate_explanation(result: dict[str, Any]) -> dict[str, Any]:
    enriched_result = dict(result)
    enriched_result["explanation"] = _build_explanation(enriched_result)
    return enriched_result


def _build_explanation(result: dict[str, Any]) -> str:
    discrepancy_type = result.get("discrepancy_type")
    confidence = float(result.get("confidence", 0.0))
    date_difference_days = result.get("date_difference_days")

    explanations = {
        "EXACT_MATCH": "Transaction matched exactly by amount, currency and date.",
        "PARTIAL_MATCH": _partial_match_explanation(result, confidence, date_difference_days),
        "MISSING_IN_BANK": "Internal ledger transaction was not found in the bank statement.",
        "MISSING_IN_LEDGER": "Bank transaction was not found in the internal ledger.",
        "AMOUNT_MISMATCH": "Transaction is likely related, but the amount differs between the sources.",
        "DATE_MISMATCH": _date_mismatch_explanation(confidence, date_difference_days),
        "COUNTERPARTY_MISMATCH": "Transaction amount and timing are close, but the counterparty names differ noticeably.",
        "DESCRIPTION_MISMATCH": "Transaction likely matches, though the descriptions are not similar enough.",
        "DUPLICATE": "Potential duplicate transaction detected because repeated records share the same amount, currency and date.",
        "LOW_CONFIDENCE_MATCH": "Potential transaction match found, but the confidence is too low for a reliable reconciliation decision.",
    }

    explanation = explanations.get(discrepancy_type)
    if isinstance(explanation, str):
        base_explanation = explanation
    else:
        base_explanation = _partial_match_explanation(result, confidence, date_difference_days)

    if result.get("is_suspicious"):
        anomaly_score = float(result.get("anomaly_score", 0.0))
        return (
            f"{base_explanation} Anomaly detection flagged this operation as suspicious "
            f"(score: {anomaly_score:.2f})."
        )
    return base_explanation


def _partial_match_explanation(
    result: dict[str, Any],
    confidence: float,
    date_difference_days: int | None,
) -> str:
    reasons: list[str] = []
    score_breakdown = result.get("score_breakdown", {})

    if score_breakdown.get("amount_score", 0.0) > 0:
        reasons.append("amount is equal")
    if score_breakdown.get("date_score", 0.0) > 0 and date_difference_days:
        reasons.append(f"date differs by {date_difference_days} day{'s' if date_difference_days != 1 else ''}")
    if score_breakdown.get("counterparty_score", 0.0) >= 0.12:
        reasons.append("counterparty name is similar")
    if score_breakdown.get("description_score", 0.0) >= 0.12:
        reasons.append("description is similar")

    if not reasons:
        return "Transaction partially matches based on fuzzy comparison across amount, date and text fields."

    return f"Transaction likely matches: {', '.join(reasons)}. Confidence score: {confidence:.2f}."


def _date_mismatch_explanation(confidence: float, date_difference_days: int | None) -> str:
    if isinstance(date_difference_days, int):
        return (
            "Transaction likely matches, but date differs by "
            f"{date_difference_days} day{'s' if date_difference_days != 1 else ''}. "
            f"Confidence score: {confidence:.2f}."
        )
    return f"Transaction likely matches, but the dates do not align well enough. Confidence score: {confidence:.2f}."
