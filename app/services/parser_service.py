from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "bank": {
        "bank_txn_id",
        "date",
        "amount",
        "currency",
        "counterparty",
        "description",
    },
    "ledger": {
        "ledger_txn_id",
        "date",
        "amount",
        "currency",
        "counterparty",
        "description",
    },
}


def load_bank_statement(file_path: str | Path) -> pd.DataFrame:
    return _load_tabular_file(file_path=file_path, dataset_type="bank")


def load_internal_ledger(file_path: str | Path) -> pd.DataFrame:
    return _load_tabular_file(file_path=file_path, dataset_type="ledger")


def _load_tabular_file(file_path: str | Path, dataset_type: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    dataframe = _read_file(path)
    _validate_columns(dataframe, dataset_type=dataset_type)
    return dataframe


def _read_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".xlsx":
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {path.suffix}. Supported formats are CSV and XLSX.")


def _validate_columns(dataframe: pd.DataFrame, dataset_type: str) -> None:
    required_columns = REQUIRED_COLUMNS[dataset_type]
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns for {dataset_type} dataset: {missing}")
