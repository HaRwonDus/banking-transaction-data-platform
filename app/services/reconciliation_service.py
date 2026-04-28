from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.services.anomaly_service import detect_anomalies
from app.services.discrepancy_service import detect_discrepancies
from app.services.explanation_service import generate_explanation
from app.services.match_service import match_transactions
from app.services.parser_service import load_bank_statement, load_internal_ledger
from app.services.risk_service import calculate_risk


def reconcile(
    bank_source: str | Path | pd.DataFrame,
    ledger_source: str | Path | pd.DataFrame,
) -> list[dict[str, Any]]:
    bank_df = _coerce_dataframe(bank_source, source_type="bank")
    ledger_df = _coerce_dataframe(ledger_source, source_type="ledger")

    matched_results = match_transactions(bank_df, ledger_df)
    matched_results = detect_anomalies(bank_df, ledger_df, matched_results)
    enriched_results = []

    for result in matched_results:
        with_discrepancy = detect_discrepancies(result)
        with_risk = calculate_risk(with_discrepancy)
        with_explanation = generate_explanation(with_risk)
        enriched_results.append(_serialize_result(with_explanation))

    return enriched_results


def _coerce_dataframe(source: str | Path | pd.DataFrame, source_type: str) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()
    if source_type == "bank":
        return load_bank_statement(source)
    return load_internal_ledger(source)


def _serialize_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "bank_txn_id": result.get("bank_txn_id"),
        "ledger_txn_id": result.get("ledger_txn_id"),
        "status": result.get("status"),
        "confidence": result.get("confidence"),
        "discrepancy_type": result.get("discrepancy_type"),
        "risk_score": result.get("risk_score"),
        "risk_level": result.get("risk_level"),
        "explanation": result.get("explanation"),
        "matching_method": result.get("matching_method"),
        "date_difference_days": result.get("date_difference_days"),
        "score_breakdown": result.get("score_breakdown"),
        "anomaly_score": result.get("anomaly_score", 0.0),
        "is_suspicious": result.get("is_suspicious", False),
    }
