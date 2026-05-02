from app.services.synthetic_data_service import generate_synthetic_reconciliation_data


def test_generate_synthetic_reconciliation_data_returns_frames():
    dataset = generate_synthetic_reconciliation_data(transaction_count=16, seed=123)

    assert not dataset.bank_df.empty
    assert not dataset.ledger_df.empty
    assert len(dataset.ground_truth_df) == 16
    assert {"bank_txn_id", "date", "amount", "currency", "counterparty", "description"} <= set(dataset.bank_df.columns)


def test_generate_synthetic_reconciliation_data_with_heuristic_provider():
    dataset = generate_synthetic_reconciliation_data(
        transaction_count=8,
        seed=123,
        llm_provider="heuristic",
    )

    assert len(dataset.ground_truth_df) == 8
