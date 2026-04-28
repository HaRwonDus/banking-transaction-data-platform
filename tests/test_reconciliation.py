import pandas as pd

from app.services.reconciliation_service import reconcile


def test_reconcile_returns_enriched_results():
    bank_df = pd.DataFrame(
        [
            {
                "bank_txn_id": "B001",
                "date": "2026-04-01",
                "amount": 15000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Payment from client A",
            },
            {
                "bank_txn_id": "B002",
                "date": "2026-04-02",
                "amount": 25000,
                "currency": "KZT",
                "counterparty": "Halyk Bank",
                "description": "Invoice payment Alpha LLP",
            },
            {
                "bank_txn_id": "B003",
                "date": "2026-04-03",
                "amount": 10000,
                "currency": "KZT",
                "counterparty": "Jusan Bank",
                "description": "Service fee",
            },
        ]
    )
    ledger_df = pd.DataFrame(
        [
            {
                "ledger_txn_id": "L001",
                "date": "2026-04-01",
                "amount": 15000,
                "currency": "KZT",
                "counterparty": "KaspiBank",
                "description": "Client A payment",
            },
            {
                "ledger_txn_id": "L002",
                "date": "2026-04-03",
                "amount": 25000,
                "currency": "KZT",
                "counterparty": "Alpha LLP",
                "description": "Invoice Alpha payment",
            },
        ]
    )

    results = reconcile(bank_df, ledger_df)

    assert len(results) == 3

    assert results[0]["bank_txn_id"] == "B001"
    assert results[0]["discrepancy_type"] == "EXACT_MATCH"
    assert results[0]["risk_level"] == "low"

    assert results[1]["bank_txn_id"] == "B002"
    assert results[1]["discrepancy_type"] == "DATE_MISMATCH"
    assert results[1]["risk_level"] == "medium"

    assert results[2]["bank_txn_id"] == "B003"
    assert results[2]["discrepancy_type"] == "MISSING_IN_LEDGER"
    assert results[2]["risk_level"] == "high"
