from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def create_fine_tuning_job(
    training_jsonl_path: str | Path,
    base_model: str,
    validation_jsonl_path: str | Path | None = None,
    suffix: str | None = None,
    metadata: dict[str, str] | None = None,
    wait_for_completion: bool = False,
    poll_interval_seconds: int = 30,
    wandb_logger=None,
) -> dict[str, Any]:
    client = _build_openai_client()
    training_path = Path(training_jsonl_path)
    validation_path = Path(validation_jsonl_path) if validation_jsonl_path is not None else None

    with training_path.open("rb") as training_handle:
        training_file = client.files.create(
            file=training_handle,
            purpose="fine-tune",
        )

    validation_file_id = None
    if validation_path is not None and validation_path.exists() and validation_path.stat().st_size > 0:
        with validation_path.open("rb") as validation_handle:
            validation_file = client.files.create(
                file=validation_handle,
                purpose="fine-tune",
            )
            validation_file_id = validation_file.id

    job_kwargs = {
        "model": base_model,
        "training_file": training_file.id,
        "metadata": metadata or {},
    }
    if validation_file_id is not None:
        job_kwargs["validation_file"] = validation_file_id
    if suffix:
        job_kwargs["suffix"] = suffix

    job = client.fine_tuning.jobs.create(**job_kwargs)

    result = {
        "job_id": job.id,
        "status": job.status,
        "base_model": base_model,
        "training_file_id": training_file.id,
        "validation_file_id": validation_file_id,
        "fine_tuned_model": getattr(job, "fine_tuned_model", None),
    }

    if wait_for_completion:
        result.update(
            wait_for_fine_tuning_job(
                job_id=job.id,
                poll_interval_seconds=poll_interval_seconds,
                wandb_logger=wandb_logger,
            )
        )

    return result


def wait_for_fine_tuning_job(
    job_id: str,
    poll_interval_seconds: int = 30,
    timeout_seconds: int = 3600,
    wandb_logger=None,
) -> dict[str, Any]:
    start_time = time.time()

    while True:
        status_payload = get_fine_tuning_job_status(job_id, wandb_logger=wandb_logger)
        status = status_payload["status"]

        if status in {"succeeded", "failed", "cancelled"}:
            return status_payload

        if time.time() - start_time >= timeout_seconds:
            status_payload["timed_out"] = True
            return status_payload

        time.sleep(poll_interval_seconds)


def get_fine_tuning_job_status(job_id: str, wandb_logger=None) -> dict[str, Any]:
    client = _build_openai_client()
    job = client.fine_tuning.jobs.retrieve(job_id)
    events = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job_id, limit=50)
    checkpoints = client.fine_tuning.jobs.list_checkpoints(fine_tuning_job_id=job_id, limit=20)

    checkpoint_metrics = []
    for checkpoint in getattr(checkpoints, "data", []):
        metrics = getattr(checkpoint, "metrics", None)
        if metrics:
            metrics_payload = dict(metrics)
            metrics_payload["step_number"] = getattr(checkpoint, "step_number", None)
            checkpoint_metrics.append(metrics_payload)
            if wandb_logger is not None:
                wandb_logger.log_metrics(
                    {
                        key: value
                        for key, value in metrics_payload.items()
                        if isinstance(value, (int, float))
                    }
                )

    event_messages = [getattr(event, "message", "") for event in getattr(events, "data", [])]
    result = {
        "job_id": job.id,
        "status": job.status,
        "fine_tuned_model": getattr(job, "fine_tuned_model", None),
        "result_files": list(getattr(job, "result_files", []) or []),
        "training_file": getattr(job, "training_file", None),
        "validation_file": getattr(job, "validation_file", None),
        "events": event_messages,
        "checkpoints_logged": len(checkpoint_metrics),
    }

    if checkpoint_metrics:
        latest_checkpoint = checkpoint_metrics[0]
        for metric_name, metric_value in latest_checkpoint.items():
            if isinstance(metric_value, (int, float)):
                result[f"latest_{metric_name}"] = metric_value

    return result


def _build_openai_client():
    try:
        from openai import OpenAI
    except ModuleNotFoundError as exc:
        raise RuntimeError("OpenAI SDK is not installed. Install the openai package first.") from exc

    try:
        return OpenAI()
    except Exception as exc:
        raise RuntimeError("Failed to initialize OpenAI client. Check OPENAI_API_KEY.") from exc
