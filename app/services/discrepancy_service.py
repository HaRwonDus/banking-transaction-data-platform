from __future__ import annotations

from typing import Any


def detect_discrepancies(match_result: dict[str, Any]) -> dict[str, Any]:
    discrepancy_type = _resolve_discrepancy_type(match_result)
    enriched_result = dict(match_result)
    enriched_result["discrepancy_type"] = discrepancy_type
    return enriched_result


def _resolve_discrepancy_type(match_result: dict[str, Any]) -> str:
    bank_record = match_result.get("bank_record")
    ledger_record = match_result.get("ledger_record")

    if match_result.get("bank_is_duplicate") or match_result.get("ledger_is_duplicate"):
        return "DUPLICATE"

    if bank_record is None and ledger_record is not None:
        return "MISSING_IN_BANK"

    if ledger_record is None and bank_record is not None:
        return "MISSING_IN_LEDGER"

    if match_result.get("matching_method") == "exact":
        return "EXACT_MATCH"

    if match_result.get("status") == "unmatched":
        return "LOW_CONFIDENCE_MATCH"

    if _is_amount_mismatch(bank_record, ledger_record):
        return "AMOUNT_MISMATCH"

    if _is_date_mismatch(match_result):
        return "DATE_MISMATCH"

    if _is_low_confidence_partial(match_result):
        return "LOW_CONFIDENCE_MATCH"

    if _is_counterparty_mismatch(match_result):
        return "COUNTERPARTY_MISMATCH"

    if _is_description_mismatch(match_result):
        return "DESCRIPTION_MISMATCH"

    return "PARTIAL_MATCH"


def _is_amount_mismatch(bank_record: dict[str, Any] | None, ledger_record: dict[str, Any] | None) -> bool:
    if bank_record is None or ledger_record is None:
        return False
    bank_amount = bank_record.get("amount")
    ledger_amount = ledger_record.get("amount")
    if bank_amount is None or ledger_amount is None:
        return False
    return abs(float(bank_amount) - float(ledger_amount)) >= 0.0001


def _is_date_mismatch(match_result: dict[str, Any]) -> bool:
    date_difference_days = match_result.get("date_difference_days")
    return isinstance(date_difference_days, int) and date_difference_days > 0


def _is_counterparty_mismatch(match_result: dict[str, Any]) -> bool:
    score = match_result.get("score_breakdown", {}).get("counterparty_score", 0.0)
    return score < 0.12


def _is_description_mismatch(match_result: dict[str, Any]) -> bool:
    score = match_result.get("score_breakdown", {}).get("description_score", 0.0)
    return score < 0.12


def _is_low_confidence_partial(match_result: dict[str, Any]) -> bool:
    confidence = float(match_result.get("confidence", 0.0))
    return match_result.get("status") == "partial_match" and confidence < 0.75
