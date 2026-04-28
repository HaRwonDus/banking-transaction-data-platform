import pandas as pd

from app.utils.date_utils import parse_date
from app.utils.text_utils import normalize_free_text


TEXT_COLUMNS = ("counterparty", "description")


def normalize_date(value: object) -> str | None:
    parsed = parse_date(value)
    if parsed is None:
        return None
    return parsed.strftime("%Y-%m-%d")


def normalize_amount(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    normalized = str(value).strip()
    if not normalized:
        return None

    normalized = normalized.replace(" ", "")
    normalized = normalized.replace(",", ".")

    if normalized.count(".") > 1:
        parts = normalized.split(".")
        normalized = "".join(parts[:-1]) + "." + parts[-1]

    return float(normalized)


def normalize_currency(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip().upper()
    return normalized or None


def normalize_text(value: object) -> str:
    return normalize_free_text(value)


def normalize_counterparty(value: object) -> str:
    normalized = normalize_text(value)
    alias_map = {
        "kaspibank": "kaspi bank",
        "kaspi": "kaspi bank",
        "jusanbank": "jusan bank",
        "jusan": "jusan bank",
        "halykbank": "halyk bank",
    }
    collapsed = normalized.replace(" ", "")
    return alias_map.get(collapsed, normalized)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized_df = df.copy()

    if "date" in normalized_df.columns:
        normalized_df["date"] = normalized_df["date"].apply(normalize_date)
    if "amount" in normalized_df.columns:
        normalized_df["amount"] = normalized_df["amount"].apply(normalize_amount)
    if "currency" in normalized_df.columns:
        normalized_df["currency"] = normalized_df["currency"].apply(normalize_currency)
    if "counterparty" in normalized_df.columns:
        normalized_df["counterparty"] = normalized_df["counterparty"].apply(normalize_counterparty)

    for column in TEXT_COLUMNS:
        if column in normalized_df.columns and column != "counterparty":
            normalized_df[column] = normalized_df[column].apply(normalize_text)

    return normalized_df
