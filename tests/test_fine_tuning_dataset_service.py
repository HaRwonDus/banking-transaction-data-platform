import json

import pandas as pd

from app.services.fine_tuning_dataset_service import (
    export_supervised_fine_tuning_jsonl,
    split_fine_tuning_dataframe,
)


def test_export_supervised_fine_tuning_jsonl_writes_messages(tmp_path):
    dataframe = pd.DataFrame(
        [
            {
                "input_text": "bank_txn_id=B1; confidence=0.91",
                "target_status": "matched",
                "target_discrepancy_type": "EXACT_MATCH",
                "risk_level": "low",
                "ai_recommended_action": "auto_close",
                "ai_review_summary": "Looks good",
                "is_suspicious": False,
            }
        ]
    )

    output_path = export_supervised_fine_tuning_jsonl(dataframe, tmp_path / "train.jsonl")

    line = output_path.read_text(encoding="utf-8").strip()
    payload = json.loads(line)
    assert len(payload["messages"]) == 3
    assert payload["messages"][1]["role"] == "user"


def test_split_fine_tuning_dataframe_creates_validation_for_large_dataset():
    dataframe = pd.DataFrame([{"input_text": str(index)} for index in range(20)])

    training_df, validation_df = split_fine_tuning_dataframe(dataframe, validation_ratio=0.2)

    assert len(training_df) == 16
    assert len(validation_df) == 4
