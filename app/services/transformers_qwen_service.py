from __future__ import annotations

import json
from typing import Any

from app.services.local_inference_service import (
    build_local_qwen_engine,
    extract_json_array,
    extract_json_object,
)


def generate_synthetic_scenarios_with_local_qwen(
    count: int,
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path: str | None = None,
) -> list[dict[str, Any]]:
    engine = build_local_qwen_engine(model_name=model, adapter_path=adapter_path, max_new_tokens=512)
    response = engine.chat(
        system_prompt="Return only a JSON array of synthetic reconciliation scenarios.",
        user_prompt=json.dumps(
            {
                "task": "Generate reconciliation scenarios as JSON array.",
                "count": count,
                "allowed_scenarios": [
                    "exact",
                    "date_shift",
                    "amount_mismatch",
                    "missing_in_ledger",
                    "missing_in_bank",
                    "counterparty_variation",
                    "description_variation",
                    "duplicate",
                ],
                "fields": [
                    "scenario",
                    "counterparty",
                    "description",
                    "amount",
                    "date_shift_days",
                    "ledger_amount_delta",
                    "missing_side",
                ],
            },
            ensure_ascii=True,
        ),
    )
    return extract_json_array(response) or []


def review_results_with_local_qwen(
    metrics: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path: str | None = None,
) -> str | None:
    try:
        engine = build_local_qwen_engine(model_name=model, adapter_path=adapter_path, max_new_tokens=220)
        return engine.chat(
            system_prompt="You are a senior reconciliation analyst.",
            user_prompt=json.dumps(
                {
                    "task": "Review reconciliation outcomes",
                    "metrics": metrics,
                    "sample_results": sample_rows,
                    "instructions": [
                        "Summarize the main risks.",
                        "Mention suspicious or high-risk patterns.",
                        "Recommend next actions.",
                        "Keep the answer under 120 words.",
                    ],
                },
                ensure_ascii=True,
            ),
        ).strip()
    except RuntimeError:
        return None


def classify_row_with_local_qwen(
    record: dict[str, Any],
    model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path: str | None = None,
) -> dict[str, Any] | None:
    try:
        engine = build_local_qwen_engine(model_name=model, adapter_path=adapter_path, max_new_tokens=180)
        response = engine.chat(
            system_prompt="Return JSON only.",
            user_prompt=json.dumps(
                {
                    "task": "Classify the reconciliation row and recommend the next action.",
                    "record": record,
                    "return_fields": [
                        "predicted_status",
                        "discrepancy_type",
                        "risk_level",
                        "recommended_action",
                        "is_suspicious",
                        "review_summary",
                    ],
                },
                ensure_ascii=True,
            ),
        )
    except RuntimeError:
        return None
    return extract_json_object(response)


def normalize_qwen_scenario(raw: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "scenario": str(raw.get("scenario", "exact")),
        "counterparty": str(raw.get("counterparty", f"AI Counterparty {index + 1}")),
        "description": str(raw.get("description", f"AI generated scenario {index + 1}")),
        "amount": int(raw.get("amount", 10000)),
        "date_shift_days": int(raw.get("date_shift_days", 0)),
        "ledger_amount_delta": int(raw.get("ledger_amount_delta", 0)),
        "missing_side": raw.get("missing_side"),
    }
