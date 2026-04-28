from typing import Optional

from pydantic import BaseModel


class ReconciliationResult(BaseModel):
    bank_txn_id: Optional[str] = None
    ledger_txn_id: Optional[str] = None
    status: str
    confidence: float
    discrepancy_type: str
    risk_score: int
    risk_level: str
    explanation: str

