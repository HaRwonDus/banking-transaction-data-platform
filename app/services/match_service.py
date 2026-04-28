from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from app.services.normalize_service import normalize_dataframe
from app.utils.date_utils import parse_date


AMOUNT_WEIGHT = 0.4
DATE_WEIGHT = 0.2
COUNTERPARTY_WEIGHT = 0.2
DESCRIPTION_WEIGHT = 0.2


def match_transactions(bank_df: pd.DataFrame, ledger_df: pd.DataFrame) -> list[dict[str, Any]]:
    normalized_bank = normalize_dataframe(bank_df)
    normalized_ledger = normalize_dataframe(ledger_df)

    bank_records = _prepare_records(normalized_bank, "bank")
    ledger_records = _prepare_records(normalized_ledger, "ledger")
    matched_ledger_indices: set[int] = set()
    results: list[dict[str, Any]] = []

    for bank_index, bank_record in enumerate(bank_records):
        exact_match_index = _find_exact_match(
            bank_record=bank_record,
            ledger_records=ledger_records,
            matched_ledger_indices=matched_ledger_indices,
        )

        if exact_match_index is not None:
            matched_ledger_indices.add(exact_match_index)
            ledger_record = ledger_records[exact_match_index]
            results.append(
                _build_result(
                    bank_record=bank_record,
                    ledger_record=ledger_record,
                    status="matched",
                    confidence=1.0,
                    matching_method="exact",
                    score_breakdown={
                        "amount_score": AMOUNT_WEIGHT,
                        "date_score": DATE_WEIGHT,
                        "counterparty_score": COUNTERPARTY_WEIGHT,
                        "description_score": DESCRIPTION_WEIGHT,
                        "total_confidence": 1.0,
                    },
                    date_difference_days=0,
                    bank_index=bank_index,
                    ledger_index=exact_match_index,
                )
            )
            continue

        fuzzy_match = _find_best_fuzzy_match(
            bank_record=bank_record,
            ledger_records=ledger_records,
            matched_ledger_indices=matched_ledger_indices,
        )

        if fuzzy_match is None:
            results.append(
                _build_result(
                    bank_record=bank_record,
                    ledger_record=None,
                    status="unmatched",
                    confidence=0.0,
                    matching_method="none",
                    score_breakdown={
                        "amount_score": 0.0,
                        "date_score": 0.0,
                        "counterparty_score": 0.0,
                        "description_score": 0.0,
                        "total_confidence": 0.0,
                    },
                    date_difference_days=None,
                    bank_index=bank_index,
                    ledger_index=None,
                )
            )
            continue

        matched_ledger_indices.add(fuzzy_match["ledger_index"])
        results.append(
            _build_result(
                bank_record=bank_record,
                ledger_record=fuzzy_match["ledger_record"],
                status=fuzzy_match["status"],
                confidence=fuzzy_match["confidence"],
                matching_method="fuzzy",
                score_breakdown=fuzzy_match["score_breakdown"],
                date_difference_days=fuzzy_match["date_difference_days"],
                bank_index=bank_index,
                ledger_index=fuzzy_match["ledger_index"],
            )
        )

    for ledger_index, ledger_record in enumerate(ledger_records):
        if ledger_index in matched_ledger_indices:
            continue

        results.append(
            _build_result(
                bank_record=None,
                ledger_record=ledger_record,
                status="unmatched",
                confidence=0.0,
                matching_method="none",
                score_breakdown={
                    "amount_score": 0.0,
                    "date_score": 0.0,
                    "counterparty_score": 0.0,
                    "description_score": 0.0,
                    "total_confidence": 0.0,
                },
                date_difference_days=None,
                bank_index=None,
                ledger_index=ledger_index,
            )
        )

    return results


def _find_exact_match(
    bank_record: dict[str, Any],
    ledger_records: list[dict[str, Any]],
    matched_ledger_indices: set[int],
) -> int | None:
    for ledger_index, ledger_record in enumerate(ledger_records):
        if ledger_index in matched_ledger_indices:
            continue
        if _is_exact_match(bank_record, ledger_record):
            return ledger_index
    return None


def _is_exact_match(bank_record: dict[str, Any], ledger_record: dict[str, Any]) -> bool:
    return (
        _amounts_equal(bank_record.get("amount"), ledger_record.get("amount"))
        and bank_record.get("currency") == ledger_record.get("currency")
        and bank_record.get("date") == ledger_record.get("date")
    )


def _find_best_fuzzy_match(
    bank_record: dict[str, Any],
    ledger_records: list[dict[str, Any]],
    matched_ledger_indices: set[int],
) -> dict[str, Any] | None:
    best_match: dict[str, Any] | None = None

    for ledger_index, ledger_record in enumerate(ledger_records):
        if ledger_index in matched_ledger_indices:
            continue

        score_breakdown = _calculate_fuzzy_scores(bank_record, ledger_record)
        confidence = round(score_breakdown["total_confidence"], 2)
        status = _resolve_status(confidence)

        if status == "unmatched":
            continue

        candidate = {
            "ledger_index": ledger_index,
            "ledger_record": ledger_record,
            "confidence": confidence,
            "status": status,
            "score_breakdown": score_breakdown,
            "date_difference_days": _date_difference_days(
                bank_record.get("date"),
                ledger_record.get("date"),
            ),
        }

        if best_match is None or candidate["confidence"] > best_match["confidence"]:
            best_match = candidate
            continue

        if (
            best_match is not None
            and candidate["confidence"] == best_match["confidence"]
            and _is_better_tie_break(candidate, best_match)
        ):
            best_match = candidate

    return best_match


def _calculate_fuzzy_scores(
    bank_record: dict[str, Any],
    ledger_record: dict[str, Any],
) -> dict[str, float]:
    amount_score = AMOUNT_WEIGHT if _amounts_equal(bank_record.get("amount"), ledger_record.get("amount")) else 0.0

    date_difference_days = _date_difference_days(bank_record.get("date"), ledger_record.get("date"))
    date_score = DATE_WEIGHT if date_difference_days is not None and date_difference_days <= 2 else 0.0

    counterparty_similarity = fuzz.ratio(
        bank_record.get("counterparty", ""),
        ledger_record.get("counterparty", ""),
    ) / 100
    counterparty_score = round(counterparty_similarity * COUNTERPARTY_WEIGHT, 4)

    description_similarity = fuzz.ratio(
        bank_record.get("description", ""),
        ledger_record.get("description", ""),
    ) / 100
    description_score = round(description_similarity * DESCRIPTION_WEIGHT, 4)

    total_confidence = round(amount_score + date_score + counterparty_score + description_score, 4)

    return {
        "amount_score": amount_score,
        "date_score": date_score,
        "counterparty_score": counterparty_score,
        "description_score": description_score,
        "total_confidence": total_confidence,
    }


def _resolve_status(confidence: float) -> str:
    if confidence >= 0.85:
        return "matched"
    if confidence >= 0.65:
        return "partial_match"
    return "unmatched"


def _date_difference_days(bank_date: Any, ledger_date: Any) -> int | None:
    parsed_bank_date = parse_date(bank_date)
    parsed_ledger_date = parse_date(ledger_date)
    if parsed_bank_date is None or parsed_ledger_date is None:
        return None
    return abs((parsed_bank_date - parsed_ledger_date).days)


def _amounts_equal(bank_amount: Any, ledger_amount: Any) -> bool:
    if bank_amount is None or ledger_amount is None:
        return False
    return abs(float(bank_amount) - float(ledger_amount)) < 0.0001


def _is_better_tie_break(candidate: dict[str, Any], current_best: dict[str, Any]) -> bool:
    candidate_date_diff = candidate["date_difference_days"]
    current_best_date_diff = current_best["date_difference_days"]

    if candidate_date_diff is None:
        return False
    if current_best_date_diff is None:
        return True
    return candidate_date_diff < current_best_date_diff


def _build_result(
    bank_record: dict[str, Any] | None,
    ledger_record: dict[str, Any] | None,
    status: str,
    confidence: float,
    matching_method: str,
    score_breakdown: dict[str, float],
    date_difference_days: int | None,
    bank_index: int | None,
    ledger_index: int | None,
) -> dict[str, Any]:
    return {
        "bank_txn_id": None if bank_record is None else bank_record.get("bank_txn_id"),
        "ledger_txn_id": None if ledger_record is None else ledger_record.get("ledger_txn_id"),
        "status": status,
        "confidence": confidence,
        "matching_method": matching_method,
        "date_difference_days": date_difference_days,
        "score_breakdown": score_breakdown,
        "bank_record": bank_record,
        "ledger_record": ledger_record,
        "bank_index": bank_index,
        "ledger_index": ledger_index,
        "bank_is_duplicate": False if bank_record is None else bank_record.get("_is_duplicate", False),
        "ledger_is_duplicate": False if ledger_record is None else ledger_record.get("_is_duplicate", False),
    }


def _prepare_records(dataframe: pd.DataFrame, source_prefix: str) -> list[dict[str, Any]]:
    prepared = dataframe.copy()
    duplicate_key_columns = [column for column in ("date", "amount", "currency") if column in prepared.columns]

    if duplicate_key_columns:
        duplicate_counts = (
            prepared.groupby(duplicate_key_columns, dropna=False)
            .size()
            .reset_index(name=f"_{source_prefix}_duplicate_count")
        )
        prepared = prepared.merge(duplicate_counts, on=duplicate_key_columns, how="left")
        prepared["_is_duplicate"] = prepared[f"_{source_prefix}_duplicate_count"] > 1
    else:
        prepared[f"_{source_prefix}_duplicate_count"] = 1
        prepared["_is_duplicate"] = False

    return prepared.to_dict(orient="records")


class _FallbackFuzz:
    @staticmethod
    def ratio(left: str, right: str) -> float:
        return SequenceMatcher(None, left, right).ratio() * 100


try:
    from rapidfuzz import fuzz as _rapidfuzz

    fuzz = _rapidfuzz
except ModuleNotFoundError:
    fuzz = _FallbackFuzz()
