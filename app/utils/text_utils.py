import re

import pandas as pd


def normalize_free_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""

    normalized = str(value).lower().strip()
    normalized = re.sub(r"[.,\-_]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()

