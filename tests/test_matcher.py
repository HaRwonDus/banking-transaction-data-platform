import pandas as pd

from app.services.match_service import match_transactions


def test_match_transactions_returns_exact_match():
    bank_df = pd.DataFrame(
        [
            {
                "bank_txn_id": "B001",
                "date": "2026-04-01",
                "amount": 15000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Payment from client A",
            }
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
            }
        ]
    )

    results = match_transactions(bank_df, ledger_df)

    assert len(results) == 1
    assert results[0]["status"] == "matched"
    assert results[0]["confidence"] == 1.0
    assert results[0]["matching_method"] == "exact"


def test_match_transactions_returns_partial_match_for_fuzzy_candidate():
    bank_df = pd.DataFrame(
        [
            {
                "bank_txn_id": "B002",
                "date": "2026-04-02",
                "amount": 25000,
                "currency": "KZT",
                "counterparty": "Halyk Bank",
                "description": "Invoice payment Alpha LLP",
            }
        ]
    )
    ledger_df = pd.DataFrame(
        [
            {
                "ledger_txn_id": "L002",
                "date": "2026-04-03",
                "amount": 25000,
                "currency": "KZT",
                "counterparty": "Alpha LLP",
                "description": "Invoice Alpha payment",
            }
        ]
    )

    results = match_transactions(bank_df, ledger_df)

    assert len(results) == 1
    assert results[0]["status"] == "partial_match"
    assert 0.65 <= results[0]["confidence"] < 0.85
    assert results[0]["matching_method"] == "fuzzy"
    assert results[0]["date_difference_days"] == 1


def test_match_transactions_returns_unmatched_records_from_both_sides():
    bank_df = pd.DataFrame(
        [
            {
                "bank_txn_id": "B003",
                "date": "2026-04-10",
                "amount": 999,
                "currency": "KZT",
                "counterparty": "Unknown Bank",
                "description": "No pair",
            }
        ]
    )
    ledger_df = pd.DataFrame(
        [
            {
                "ledger_txn_id": "L003",
                "date": "2026-04-01",
                "amount": 15000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Different transaction",
            }
        ]
    )

    results = match_transactions(bank_df, ledger_df)

    assert len(results) == 2
    assert results[0]["bank_txn_id"] == "B003"
    assert results[0]["ledger_txn_id"] is None
    assert results[0]["status"] == "unmatched"
    assert results[1]["bank_txn_id"] is None
    assert results[1]["ledger_txn_id"] == "L003"
    assert results[1]["status"] == "unmatched"


def test_match_transactions_uses_best_available_ledger_once():
    bank_df = pd.DataFrame(
        [
            {
                "bank_txn_id": "B100",
                "date": "2026-04-05",
                "amount": 5000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Subscription payment",
            }
        ]
    )
    ledger_df = pd.DataFrame(
        [
            {
                "ledger_txn_id": "L100",
                "date": "2026-04-07",
                "amount": 5000,
                "currency": "KZT",
                "counterparty": "KaspiBank",
                "description": "Subscription payment monthly",
            },
            {
                "ledger_txn_id": "L101",
                "date": "2026-04-20",
                "amount": 5000,
                "currency": "KZT",
                "counterparty": "KaspiBank",
                "description": "Subscription payment monthly",
            },
        ]
    )

    results = match_transactions(bank_df, ledger_df)

    assert results[0]["ledger_txn_id"] == "L100"
    assert results[0]["date_difference_days"] == 2
