from app.services.risk_service import calculate_risk


def test_calculate_risk_for_exact_match():
    result = calculate_risk({"discrepancy_type": "EXACT_MATCH"})

    assert result["risk_score"] == 5
    assert result["risk_level"] == "low"


def test_calculate_risk_for_missing_transaction():
    result = calculate_risk({"discrepancy_type": "MISSING_IN_LEDGER"})

    assert result["risk_score"] == 90
    assert result["risk_level"] == "high"


def test_calculate_risk_for_date_mismatch():
    result = calculate_risk({"discrepancy_type": "DATE_MISMATCH"})

    assert result["risk_score"] == 45
    assert result["risk_level"] == "medium"
