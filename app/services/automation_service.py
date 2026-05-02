from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import settings
from app.services.ai_review_service import review_reconciliation_results
from app.services.fine_tuning_dataset_service import (
    export_supervised_fine_tuning_jsonl,
    split_fine_tuning_dataframe,
)
from app.services.local_training_service import LocalTrainingConfig, run_local_qwen_training
from app.services.openai_fine_tuning_service import create_fine_tuning_job
from app.services.reconciliation_service import reconcile
from app.services.report_service import generate_pdf_report
from app.services.synthetic_data_service import generate_synthetic_reconciliation_data
from app.services.wandb_service import WandbLogger


def run_simulation_pipeline(
    transaction_count: int = 50,
    openai_model: str | None = None,
    llm_provider: str = "heuristic",
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    local_adapter_path: str | None = None,
    enable_ai_review: bool = True,
    enable_wandb: bool = True,
    enable_fine_tuning: bool = False,
    enable_local_training: bool = False,
    local_training_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    local_training_epochs: int = 1,
    local_training_batch_size: int = 1,
    local_training_gradient_accumulation_steps: int = 4,
    local_training_learning_rate: float = 2e-4,
    local_training_max_seq_length: int = 1024,
    fine_tune_base_model: str | None = None,
    wait_for_fine_tuning: bool = False,
    wandb_project: str = "ai-reconciliation-system",
    wandb_entity: str | None = None,
) -> dict[str, Any]:
    run_id = datetime.utcnow().strftime("simulation_%Y%m%d_%H%M%S")
    output_dir = settings.automation_data_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = generate_synthetic_reconciliation_data(
        transaction_count=transaction_count,
        llm_provider=llm_provider,
        local_model=local_model,
        local_adapter_path=local_adapter_path,
    )
    bank_path = output_dir / "bank_statement_simulated.csv"
    ledger_path = output_dir / "internal_ledger_simulated.csv"
    ground_truth_path = output_dir / "ground_truth.csv"

    dataset.bank_df.to_csv(bank_path, index=False)
    dataset.ledger_df.to_csv(ledger_path, index=False)
    dataset.ground_truth_df.to_csv(ground_truth_path, index=False)

    reconciliation_results = reconcile(dataset.bank_df, dataset.ledger_df)
    results_df = pd.DataFrame(reconciliation_results)

    if enable_ai_review:
        review_payload = review_reconciliation_results(
            results_df,
            openai_model=openai_model,
            llm_provider=llm_provider,
            local_model=local_model,
            local_adapter_path=local_adapter_path,
        )
    else:
        review_payload = {
            "summary": "AI review disabled for this run.",
            "metrics": _build_base_metrics(results_df),
            "reviewed_df": results_df.assign(
                ai_review_summary="AI review disabled for this run.",
                ai_recommended_action="not_applicable",
            ),
        }

    reviewed_df = review_payload["reviewed_df"]
    reviewed_results_path = output_dir / "reconciliation_reviewed.csv"
    reviewed_df.to_csv(reviewed_results_path, index=False)

    fine_tune_df = _build_fine_tuning_dataset(reviewed_df, dataset.ground_truth_df)
    fine_tuning_path = output_dir / "fine_tuning_dataset.csv"
    fine_tune_df.to_csv(fine_tuning_path, index=False)
    training_df, validation_df = split_fine_tuning_dataframe(fine_tune_df)
    training_jsonl_path = export_supervised_fine_tuning_jsonl(training_df, output_dir / "train_fine_tuning.jsonl")
    validation_jsonl_path = None
    if not validation_df.empty:
        validation_jsonl_path = export_supervised_fine_tuning_jsonl(validation_df, output_dir / "validation_fine_tuning.jsonl")

    report_path = generate_pdf_report(reviewed_df.to_dict(orient="records"), output_path=output_dir / "reconciliation_report.pdf")

    metrics = _build_automation_metrics(reviewed_df, fine_tune_df)
    logger = WandbLogger(project=wandb_project, entity=wandb_entity, enabled=enable_wandb)
    logger.start(
        {
            "run_id": run_id,
            "transaction_count": transaction_count,
            "openai_model": openai_model,
            "llm_provider": llm_provider,
            "local_model": local_model,
            "ai_review_enabled": enable_ai_review,
            "fine_tuning_enabled": enable_fine_tuning,
            "local_training_enabled": enable_local_training,
            "local_training_model": local_training_model,
            "fine_tune_base_model": fine_tune_base_model,
        }
    )
    logger.log_metrics(metrics)
    logger.log_artifact_file(bank_path, f"{run_id}_bank", "dataset", {"source": "simulation"})
    logger.log_artifact_file(ledger_path, f"{run_id}_ledger", "dataset", {"source": "simulation"})
    logger.log_artifact_file(reviewed_results_path, f"{run_id}_results", "reconciliation-results", {"source": "automation"})
    logger.log_artifact_file(fine_tuning_path, f"{run_id}_fine_tuning", "training-dataset", {"format": "csv"})
    logger.log_artifact_file(training_jsonl_path, f"{run_id}_fine_tuning_train_jsonl", "training-dataset", {"format": "jsonl"})
    if validation_jsonl_path is not None:
        logger.log_artifact_file(validation_jsonl_path, f"{run_id}_fine_tuning_validation_jsonl", "training-dataset", {"format": "jsonl"})
    logger.log_artifact_file(report_path, f"{run_id}_report", "report", {"format": "pdf"})

    local_training_result = None
    if enable_local_training:
        local_training_output_dir = output_dir / "local_training"
        local_training_result = run_local_qwen_training(
            train_jsonl_path=training_jsonl_path,
            validation_jsonl_path=validation_jsonl_path,
            config=LocalTrainingConfig(
                base_model_name=local_training_model,
                output_dir=str(local_training_output_dir),
                num_train_epochs=local_training_epochs,
                per_device_train_batch_size=local_training_batch_size,
                per_device_eval_batch_size=local_training_batch_size,
                gradient_accumulation_steps=local_training_gradient_accumulation_steps,
                learning_rate=local_training_learning_rate,
                max_seq_length=local_training_max_seq_length,
            ),
            wandb_logger=logger,
        )

    fine_tuning_result = None
    if enable_fine_tuning:
        if not fine_tune_base_model:
            raise ValueError("fine_tune_base_model is required when enable_fine_tuning=True.")
        if llm_provider == "local_qwen":
            fine_tuning_result = {
                "job_id": None,
                "status": "local_dataset_ready",
                "fine_tuned_model": None,
                "base_model": fine_tune_base_model,
                "message": (
                    "Local Qwen mode prepared train/validation JSONL and W&B artifacts. "
                    "Managed OpenAI fine-tuning was skipped because llm_provider=local_qwen."
                ),
            }
            logger.finish()
            return {
                "run_id": run_id,
                "metrics": metrics,
                "files": {
                    "bank_csv": str(bank_path),
                    "ledger_csv": str(ledger_path),
                    "ground_truth_csv": str(ground_truth_path),
                    "reviewed_results_csv": str(reviewed_results_path),
                    "fine_tuning_csv": str(fine_tuning_path),
                    "training_jsonl": str(training_jsonl_path),
                    "pdf_report": str(report_path),
                },
                "ai_review_summary": review_payload["summary"],
                "fine_tuning": fine_tuning_result,
                "local_training": local_training_result,
            }
        fine_tuning_suffix = run_id.replace("simulation_", "sim_").replace(":", "_")[-18:]
        fine_tuning_result = create_fine_tuning_job(
            training_jsonl_path=training_jsonl_path,
            base_model=fine_tune_base_model,
            validation_jsonl_path=validation_jsonl_path,
            suffix=fine_tuning_suffix,
            metadata={
                "run_id": run_id,
                "source": "ai-reconciliation-system",
            },
            wait_for_completion=wait_for_fine_tuning,
            wandb_logger=logger,
        )
        fine_tuning_metrics = {
            key: value
            for key, value in fine_tuning_result.items()
            if isinstance(value, (int, float))
        }
        if fine_tuning_metrics:
            logger.log_metrics(fine_tuning_metrics)
    logger.finish()

    return {
        "run_id": run_id,
        "metrics": metrics,
        "files": {
            "bank_csv": str(bank_path),
            "ledger_csv": str(ledger_path),
            "ground_truth_csv": str(ground_truth_path),
            "reviewed_results_csv": str(reviewed_results_path),
            "fine_tuning_csv": str(fine_tuning_path),
            "training_jsonl": str(training_jsonl_path),
            "pdf_report": str(report_path),
        },
        "ai_review_summary": review_payload["summary"],
        "fine_tuning": fine_tuning_result,
        "local_training": local_training_result,
    }


def _build_base_metrics(results_df: pd.DataFrame) -> dict[str, int | float]:
    return {
        "total_transactions": int(len(results_df)),
        "matched": int((results_df["status"] == "matched").sum()),
        "partial_match": int((results_df["status"] == "partial_match").sum()),
        "unmatched": int((results_df["status"] == "unmatched").sum()),
        "high_risk": int((results_df["risk_level"] == "high").sum()),
        "avg_confidence": round(float(results_df["confidence"].mean()), 4) if not results_df.empty else 0.0,
    }


def _build_fine_tuning_dataset(reviewed_df: pd.DataFrame, ground_truth_df: pd.DataFrame) -> pd.DataFrame:
    truth_lookup = {
        str(record["bank_txn_id"]): record
        for record in ground_truth_df.to_dict(orient="records")
        if record.get("bank_txn_id") is not None
    }
    rows: list[dict[str, Any]] = []

    for record in reviewed_df.to_dict(orient="records"):
        truth_record = truth_lookup.get(str(record.get("bank_txn_id")), {})
        rows.append(
            {
                "bank_txn_id": record.get("bank_txn_id"),
                "ledger_txn_id": record.get("ledger_txn_id"),
                "input_text": (
                    f"bank_txn_id={record.get('bank_txn_id')}; ledger_txn_id={record.get('ledger_txn_id')}; "
                    f"confidence={record.get('confidence')}; discrepancy_type={record.get('discrepancy_type')}; "
                    f"risk_level={record.get('risk_level')}; explanation={record.get('explanation')}"
                ),
                "target_status": truth_record.get("expected_status", record.get("status")),
                "predicted_status": record.get("status"),
                "target_discrepancy_type": record.get("discrepancy_type"),
                "risk_level": record.get("risk_level"),
                "ai_review_summary": record.get("ai_review_summary"),
                "ai_recommended_action": record.get("ai_recommended_action"),
                "is_suspicious": record.get("is_suspicious"),
            }
        )

    return pd.DataFrame(rows)


def _build_automation_metrics(reviewed_df: pd.DataFrame, fine_tune_df: pd.DataFrame) -> dict[str, int | float | str]:
    matched = int((reviewed_df["status"] == "matched").sum())
    partial = int((reviewed_df["status"] == "partial_match").sum())
    unmatched = int((reviewed_df["status"] == "unmatched").sum())
    high_risk = int((reviewed_df["risk_level"] == "high").sum())
    suspicious = int(reviewed_df["is_suspicious"].sum()) if "is_suspicious" in reviewed_df else 0

    return {
        "matched_count": matched,
        "partial_match_count": partial,
        "unmatched_count": unmatched,
        "high_risk_count": high_risk,
        "suspicious_count": suspicious,
        "avg_confidence": round(float(reviewed_df["confidence"].mean()), 4) if not reviewed_df.empty else 0.0,
        "fine_tuning_rows": int(len(fine_tune_df)),
    }
