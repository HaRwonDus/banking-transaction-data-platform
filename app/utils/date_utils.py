from datetime import date

import pandas as pd
from dateutil import parser


def parse_date(value: object) -> date | None:
    if value is None or pd.isna(value):
        return None

    normalized = str(value).strip()
    if not normalized:
        return None

    return parser.parse(normalized).date()

