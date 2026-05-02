from pathlib import Path

from app.services.automation_service import run_simulation_pipeline


def test_run_simulation_pipeline_creates_output_files():
    result = run_simulation_pipeline(
        transaction_count=12,
        llm_provider="heuristic",
        openai_model=None,
        enable_ai_review=False,
        enable_wandb=False,
    )

    assert result["run_id"].startswith("simulation_")
    assert result["local_training"] is None
    assert "reviewed_results_csv" in result["files"]
    assert Path(result["files"]["reviewed_results_csv"]).exists()
    assert Path(result["files"]["fine_tuning_csv"]).exists()
    assert Path(result["files"]["training_jsonl"]).exists()
    assert Path(result["files"]["pdf_report"]).exists()
    assert result["metrics"]["fine_tuning_rows"] >= 1
