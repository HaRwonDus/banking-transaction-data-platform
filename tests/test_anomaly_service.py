import pandas as pd

from app.services.anomaly_service import detect_anomalies


def test_detect_anomalies_flags_large_outlier():
    bank_df = pd.DataFrame(
        [
            {"bank_txn_id": "B1", "date": "2026-04-01", "amount": 1000, "currency": "KZT", "counterparty": "A", "description": "A"},
            {"bank_txn_id": "B2", "date": "2026-04-02", "amount": 1100, "currency": "KZT", "counterparty": "A", "description": "B"},
            {"bank_txn_id": "B3", "date": "2026-04-03", "amount": 1200, "currency": "KZT", "counterparty": "A", "description": "C"},
            {"bank_txn_id": "B4", "date": "2026-04-04", "amount": 999999, "currency": "KZT", "counterparty": "Z", "description": "Very unusual transfer"},
        ]
    )
    ledger_df = pd.DataFrame(columns=["ledger_txn_id", "date", "amount", "currency", "counterparty", "description"])
    match_results = [
        {"bank_txn_id": "B1", "ledger_txn_id": None},
        {"bank_txn_id": "B2", "ledger_txn_id": None},
        {"bank_txn_id": "B3", "ledger_txn_id": None},
        {"bank_txn_id": "B4", "ledger_txn_id": None},
    ]

    results = detect_anomalies(bank_df, ledger_df, match_results)

    suspicious = {result["bank_txn_id"]: result["is_suspicious"] for result in results}
    assert suspicious["B4"] is True
