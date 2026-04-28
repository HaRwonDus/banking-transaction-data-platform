from __future__ import annotations

from typing import Any

import pandas as pd


def detect_anomalies(
    bank_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    match_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    isolation_forest = _load_isolation_forest()
    if isolation_forest is None:
        return _with_default_anomaly_fields(match_results)

    bank_scores = _build_anomaly_score_map(bank_df, "bank_txn_id")
    ledger_scores = _build_anomaly_score_map(ledger_df, "ledger_txn_id")

    enriched_results: list[dict[str, Any]] = []
    for result in match_results:
        bank_score = bank_scores.get(result.get("bank_txn_id"), 0.0)
        ledger_score = ledger_scores.get(result.get("ledger_txn_id"), 0.0)
        anomaly_score = round(max(bank_score, ledger_score), 2)

        enriched = dict(result)
        enriched["anomaly_score"] = anomaly_score
        enriched["is_suspicious"] = anomaly_score >= 0.65
        enriched_results.append(enriched)

    return enriched_results


def _build_anomaly_score_map(dataframe: pd.DataFrame, id_column: str) -> dict[str, float]:
    if dataframe.empty or id_column not in dataframe.columns or len(dataframe) < 4:
        return {}

    feature_df = _prepare_anomaly_features(dataframe)
    if feature_df.empty:
        return {}

    contamination = min(0.25, max(0.05, 1 / len(feature_df)))
    isolation_forest = _load_isolation_forest()
    if isolation_forest is None:
        return {}

    model = isolation_forest(
        contamination=contamination,
        random_state=42,
        n_estimators=100,
    )
    model.fit(feature_df)

    raw_scores = -model.score_samples(feature_df)
    normalized_scores = _normalize_scores(raw_scores)

    identifiers = dataframe.loc[feature_df.index, id_column].astype(str).tolist()
    return {
        identifier: float(score)
        for identifier, score in zip(identifiers, normalized_scores, strict=False)
    }


def _prepare_anomaly_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=dataframe.index)

    if "amount" in dataframe.columns:
        amount_series = pd.to_numeric(dataframe["amount"], errors="coerce")
        features["amount"] = amount_series
        features["amount_abs"] = amount_series.abs()

    if "date" in dataframe.columns:
        date_series = pd.to_datetime(dataframe["date"], errors="coerce")
        features["date_ordinal"] = date_series.map(lambda value: value.toordinal() if pd.notna(value) else None)
        features["day_of_week"] = date_series.dt.dayofweek
        features["day_of_month"] = date_series.dt.day

    if "description" in dataframe.columns:
        description_series = dataframe["description"].fillna("").astype(str)
        features["description_length"] = description_series.str.len()

    if "counterparty" in dataframe.columns:
        counterparty_series = dataframe["counterparty"].fillna("").astype(str)
        features["counterparty_length"] = counterparty_series.str.len()

    features = features.dropna()
    return features


def _normalize_scores(raw_scores: Any) -> list[float]:
    min_score = float(raw_scores.min())
    max_score = float(raw_scores.max())
    if abs(max_score - min_score) < 1e-9:
        return [0.0 for _ in raw_scores]
    return [round(float((score - min_score) / (max_score - min_score)), 4) for score in raw_scores]


def _load_isolation_forest():
    try:
        from sklearn.ensemble import IsolationForest
    except ModuleNotFoundError:
        return None
    return IsolationForest


def _with_default_anomaly_fields(match_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched_results: list[dict[str, Any]] = []
    for result in match_results:
        enriched = dict(result)
        enriched["anomaly_score"] = 0.0
        enriched["is_suspicious"] = False
        enriched_results.append(enriched)
    return enriched_results
