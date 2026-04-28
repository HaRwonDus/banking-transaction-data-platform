from typing import Optional

from pydantic import BaseModel, Field


class ReconciliationResult(BaseModel):
    bank_txn_id: Optional[str] = None
    ledger_txn_id: Optional[str] = None
    status: str
    confidence: float
    discrepancy_type: str
    risk_score: int
    risk_level: str
    explanation: str
    matching_method: str
    date_difference_days: Optional[int] = None
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    anomaly_score: float = 0.0
    is_suspicious: bool = False
