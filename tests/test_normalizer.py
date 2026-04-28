import pandas as pd

from app.services.normalize_service import (
    normalize_amount,
    normalize_counterparty,
    normalize_currency,
    normalize_dataframe,
    normalize_date,
    normalize_text,
)


def test_normalize_date_returns_iso_format():
    assert normalize_date("01/04/2026") == "2026-01-04"
    assert normalize_date("2026-04-01") == "2026-04-01"


def test_normalize_amount_handles_text_and_numbers():
    assert normalize_amount("15 000") == 15000.0
    assert normalize_amount("12,50") == 12.5
    assert normalize_amount(1000) == 1000.0


def test_normalize_currency_uppercases_values():
    assert normalize_currency("kzt") == "KZT"


def test_normalize_text_strips_symbols_and_spaces():
    assert normalize_text("  Invoice-payment_Alpha, LLP. ") == "invoice payment alpha llp"


def test_normalize_counterparty_aligns_aliases():
    assert normalize_counterparty("KaspiBank") == "kaspi bank"
    assert normalize_counterparty("Jusan") == "jusan bank"


def test_normalize_dataframe_applies_field_rules():
    dataframe = pd.DataFrame(
        [
            {
                "bank_txn_id": "B001",
                "date": "2026-04-01",
                "amount": "15 000",
                "currency": "kzt",
                "counterparty": "KaspiBank",
                "description": " Payment-from client A ",
            }
        ]
    )

    normalized = normalize_dataframe(dataframe)

    assert normalized.loc[0, "date"] == "2026-04-01"
    assert normalized.loc[0, "amount"] == 15000.0
    assert normalized.loc[0, "currency"] == "KZT"
    assert normalized.loc[0, "counterparty"] == "kaspi bank"
    assert normalized.loc[0, "description"] == "payment from client a"

