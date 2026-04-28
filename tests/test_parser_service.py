from pathlib import Path

import pandas as pd

from app.services.parser_service import load_bank_statement


def test_load_bank_statement_from_csv(tmp_path: Path):
    file_path = tmp_path / "bank.csv"
    dataframe = pd.DataFrame(
        [
            {
                "bank_txn_id": "B001",
                "date": "2026-04-01",
                "amount": 1000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Payment",
            }
        ]
    )
    dataframe.to_csv(file_path, index=False)

    loaded = load_bank_statement(file_path)

    assert loaded.shape == (1, 6)


def test_load_bank_statement_from_xlsx(tmp_path: Path):
    file_path = tmp_path / "bank.xlsx"
    dataframe = pd.DataFrame(
        [
            {
                "bank_txn_id": "B001",
                "date": "2026-04-01",
                "amount": 1000,
                "currency": "KZT",
                "counterparty": "Kaspi Bank",
                "description": "Payment",
            }
        ]
    )
    dataframe.to_excel(file_path, index=False)

    loaded = load_bank_statement(file_path)

    assert loaded.shape == (1, 6)
