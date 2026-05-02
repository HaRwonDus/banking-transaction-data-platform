from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import random

import pandas as pd
from app.services.transformers_qwen_service import (
    generate_synthetic_scenarios_with_local_qwen,
    normalize_qwen_scenario,
)


@dataclass
class SimulationDataset:
    bank_df: pd.DataFrame
    ledger_df: pd.DataFrame
    ground_truth_df: pd.DataFrame


def generate_synthetic_reconciliation_data(
    transaction_count: int = 50,
    seed: int = 42,
    llm_provider: str = "heuristic",
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct",
    local_adapter_path: str | None = None,
) -> SimulationDataset:
    random.seed(seed)

    base_date = date(2026, 4, 1)
    counterparties = [
        "Kaspi Bank",
        "Halyk Bank",
        "Jusan Bank",
        "ForteBank",
        "Freedom Bank",
        "CenterCredit",
        "Alpha LLP",
        "Beta LLC",
        "Delta Ltd",
    ]
    descriptions = [
        "Invoice payment",
        "Client transfer",
        "Service fee",
        "Refund order",
        "Payroll transfer",
        "Equipment purchase",
        "Loan repayment",
        "Utility payment",
    ]

    bank_rows: list[dict[str, object]] = []
    ledger_rows: list[dict[str, object]] = []
    truth_rows: list[dict[str, object]] = []

    scenario_cycle = [
        "exact",
        "date_shift",
        "amount_mismatch",
        "missing_in_ledger",
        "missing_in_bank",
        "counterparty_variation",
        "description_variation",
        "duplicate",
    ]
    ai_scenarios: list[dict[str, object]] = []
    if llm_provider == "local_qwen":
        try:
            ai_scenarios = [
                normalize_qwen_scenario(item, idx)
                for idx, item in enumerate(
                    generate_synthetic_scenarios_with_local_qwen(
                        count=transaction_count,
                        model=local_model,
                        adapter_path=local_adapter_path,
                    )
                )
            ]
        except RuntimeError:
            ai_scenarios = []

    for index in range(transaction_count):
        scenario_payload = ai_scenarios[index] if index < len(ai_scenarios) else None
        scenario = str(scenario_payload["scenario"]) if scenario_payload is not None else scenario_cycle[index % len(scenario_cycle)]
        txn_date = base_date + timedelta(days=index % 28)
        amount = int(scenario_payload["amount"]) if scenario_payload is not None else random.choice([5000, 8750, 10000, 12500, 15000, 25000, 42000, 54000, 68000, 150000])
        currency = "KZT"
        counterparty = str(scenario_payload["counterparty"]) if scenario_payload is not None else random.choice(counterparties)
        description = str(scenario_payload["description"]) if scenario_payload is not None else f"{random.choice(descriptions)} {index + 1}"

        bank_id = f"B{index + 1:04d}"
        ledger_id = f"L{index + 1:04d}"

        bank_row = {
            "bank_txn_id": bank_id,
            "date": txn_date.isoformat(),
            "amount": amount,
            "currency": currency,
            "counterparty": counterparty,
            "description": description,
        }

        ledger_row = {
            "ledger_txn_id": ledger_id,
            "date": txn_date.isoformat(),
            "amount": amount,
            "currency": currency,
            "counterparty": counterparty,
            "description": description,
        }

        expected_status = "matched"
        notes = scenario

        if scenario == "date_shift":
            shift_days = int(scenario_payload["date_shift_days"]) if scenario_payload is not None else 1
            ledger_row["date"] = (txn_date + timedelta(days=shift_days or 1)).isoformat()
            expected_status = "partial_match"
        elif scenario == "amount_mismatch":
            amount_delta = int(scenario_payload["ledger_amount_delta"]) if scenario_payload is not None else 500
            ledger_row["amount"] = amount + (amount_delta or 500)
            expected_status = "partial_match"
        elif scenario == "missing_in_ledger":
            ledger_row = None
            expected_status = "unmatched"
        elif scenario == "missing_in_bank":
            bank_row = None
            expected_status = "unmatched"
        elif scenario == "counterparty_variation":
            ledger_row["counterparty"] = counterparty.replace(" Bank", "Bank").replace(" LLP", "")
            expected_status = "matched"
        elif scenario == "description_variation":
            ledger_row["description"] = description.replace("payment", "transfer").replace("Invoice", "Invoice Alpha")
            expected_status = "partial_match"
        elif scenario == "duplicate":
            duplicate_row = dict(ledger_row)
            duplicate_row["ledger_txn_id"] = f"{ledger_id}D"
            ledger_rows.append(duplicate_row)
            expected_status = "matched"

        if scenario_payload is not None:
            missing_side = scenario_payload.get("missing_side")
            if missing_side == "ledger":
                ledger_row = None
                expected_status = "unmatched"
            elif missing_side == "bank":
                bank_row = None
                expected_status = "unmatched"

        if bank_row is not None:
            bank_rows.append(bank_row)
        if ledger_row is not None:
            ledger_rows.append(ledger_row)

        truth_rows.append(
            {
                "bank_txn_id": bank_id if bank_row is not None else None,
                "ledger_txn_id": ledger_id if ledger_row is not None else None,
                "scenario": scenario,
                "expected_status": expected_status,
                "notes": notes,
            }
        )

    return SimulationDataset(
        bank_df=pd.DataFrame(bank_rows),
        ledger_df=pd.DataFrame(ledger_rows),
        ground_truth_df=pd.DataFrame(truth_rows),
    )
