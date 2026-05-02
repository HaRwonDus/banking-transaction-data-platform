from __future__ import annotations

import json
from typing import Any

import pandas as pd
from app.services.transformers_qwen_service import classify_row_with_local_qwen, review_results_with_local_qwen


def review_reconciliation_results(
    results_df: pd.DataFrame,
    openai_model: str | None = None,
    llm_provider: str = "heuristic",
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    local_adapter_path: str | None = None,
) -> dict[str, Any]:
    metrics = _build_metrics(results_df)
    heuristic_summary = _build_heuristic_summary(metrics)

    if llm_provider == "local_qwen":
        ai_summary = review_results_with_local_qwen(
            metrics=metrics,
            sample_rows=results_df.head(12).to_dict(orient="records"),
            model=local_model,
            adapter_path=local_adapter_path,
        ) or heuristic_summary
    elif openai_model:
        ai_summary = _call_openai_review(results_df, metrics, openai_model) or heuristic_summary
    else:
        ai_summary = heuristic_summary

    reviewed_df = results_df.copy()
    reviewed_df["ai_review_summary"] = ai_summary
    if llm_provider == "local_qwen":
        reviewed_df["ai_recommended_action"] = reviewed_df.apply(
            lambda row: _row_recommendation_with_qwen(row, model=local_model, adapter_path=local_adapter_path),
            axis=1,
        )
    else:
        reviewed_df["ai_recommended_action"] = reviewed_df.apply(_row_recommendation, axis=1)

    return {
        "summary": ai_summary,
        "metrics": metrics,
        "reviewed_df": reviewed_df,
    }


def _build_metrics(results_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "total_transactions": int(len(results_df)),
        "matched": int((results_df["status"] == "matched").sum()),
        "partial_match": int((results_df["status"] == "partial_match").sum()),
        "unmatched": int((results_df["status"] == "unmatched").sum()),
        "high_risk": int((results_df["risk_level"] == "high").sum()),
        "suspicious": int(results_df.get("is_suspicious", pd.Series(dtype=bool)).sum()) if "is_suspicious" in results_df else 0,
        "avg_confidence": round(float(results_df["confidence"].mean()), 4) if not results_df.empty else 0.0,
    }


def _build_heuristic_summary(metrics: dict[str, Any]) -> str:
    return (
        "Automated AI review summary: "
        f"{metrics['matched']} matched, {metrics['partial_match']} partial matches, "
        f"{metrics['unmatched']} unmatched, {metrics['high_risk']} high-risk transactions, "
        f"average confidence {metrics['avg_confidence']:.2f}. "
        "Recommended focus: inspect unmatched and high-risk rows first, then validate partial matches."
    )


def _call_openai_review(results_df: pd.DataFrame, metrics: dict[str, Any], openai_model: str) -> str | None:
    try:
        from openai import OpenAI
    except ModuleNotFoundError:
        return None

    try:
        client = OpenAI()
        sample_rows = results_df.head(12).to_dict(orient="records")
        prompt = {
            "task": "Review reconciliation outcomes and provide a concise operational summary.",
            "metrics": metrics,
            "sample_results": sample_rows,
            "instructions": [
                "Summarize the main reconciliation risks.",
                "Mention suspicious or high-risk patterns if present.",
                "Recommend the next 2-3 actions for analysts.",
                "Keep the answer under 120 words.",
            ],
        }

        response = client.responses.create(
            model=openai_model,
            input=json.dumps(prompt, ensure_ascii=True),
        )
        return getattr(response, "output_text", None)
    except Exception:
        return None


def _row_recommendation(row: pd.Series) -> str:
    if row.get("risk_level") == "high":
        return "manual_review"
    if row.get("status") == "partial_match":
        return "verify_supporting_documents"
    if row.get("is_suspicious"):
        return "fraud_screening"
    return "auto_close"


def _row_recommendation_with_qwen(
    row: pd.Series,
    model: str,
    adapter_path: str | None,
) -> str:
    classification = classify_row_with_local_qwen(
        record=row.to_dict(),
        model=model,
        adapter_path=adapter_path,
    )
    if classification and classification.get("recommended_action"):
        return str(classification["recommended_action"])
    return _row_recommendation(row)
