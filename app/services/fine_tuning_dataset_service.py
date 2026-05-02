from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def export_supervised_fine_tuning_jsonl(
    fine_tune_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in fine_tune_df.to_dict(orient="records"):
            training_example = _build_training_example(record)
            handle.write(json.dumps(training_example, ensure_ascii=False) + "\n")

    return path


def split_fine_tuning_dataframe(
    fine_tune_df: pd.DataFrame,
    validation_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if fine_tune_df.empty:
        return fine_tune_df.copy(), fine_tune_df.copy()

    validation_size = max(1, int(len(fine_tune_df) * validation_ratio)) if len(fine_tune_df) >= 10 else 0
    if validation_size == 0:
        return fine_tune_df.copy(), pd.DataFrame(columns=fine_tune_df.columns)

    validation_df = fine_tune_df.tail(validation_size).copy()
    training_df = fine_tune_df.iloc[:-validation_size].copy()
    return training_df, validation_df


def _build_training_example(record: dict[str, object]) -> dict[str, object]:
    assistant_payload = {
        "predicted_status": record.get("target_status"),
        "discrepancy_type": record.get("target_discrepancy_type"),
        "risk_level": record.get("risk_level"),
        "recommended_action": record.get("ai_recommended_action"),
        "is_suspicious": bool(record.get("is_suspicious")),
        "review_summary": record.get("ai_review_summary"),
    }

    return {
        "messages": [
            {
                "role": "developer",
                "content": (
                    "You are a reconciliation analyst model. "
                    "Return the final classification and recommendation for the transaction comparison."
                ),
            },
            {
                "role": "user",
                "content": str(record.get("input_text", "")),
            },
            {
                "role": "assistant",
                "content": json.dumps(assistant_payload, ensure_ascii=False),
            },
        ]
    }
