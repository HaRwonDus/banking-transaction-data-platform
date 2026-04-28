from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.report_service import generate_pdf_report
from app.services.reconciliation_service import reconcile


st.set_page_config(page_title="AI Reconciliation System", layout="wide")


def main() -> None:
    st.title("AI Reconciliation System")
    st.caption("Rule-based reconciliation for bank statements and internal ledgers.")

    with st.sidebar:
        st.header("Upload CSV Files")
        bank_file = st.file_uploader("Bank statement file", type=["csv", "xlsx"])
        ledger_file = st.file_uploader("Internal ledger file", type=["csv", "xlsx"])
        run_clicked = st.button("Run reconciliation", type="primary", use_container_width=True)

        st.divider()
        st.subheader("Filters")
        risk_filter_placeholder = st.empty()
        discrepancy_filter_placeholder = st.empty()
        status_filter_placeholder = st.empty()

    if run_clicked:
        if bank_file is None or ledger_file is None:
            st.error("Please upload both CSV files before running reconciliation.")
        else:
            with st.spinner("Reconciling transactions..."):
                bank_df = _load_uploaded_dataframe(bank_file)
                ledger_df = _load_uploaded_dataframe(ledger_file)
                results = reconcile(bank_df, ledger_df)
                st.session_state["reconciliation_results"] = pd.DataFrame(results)

    results_df = st.session_state.get("reconciliation_results")
    if results_df is None or results_df.empty:
        st.info("Upload the two CSV files and click Run reconciliation to see the results.")
        return

    risk_options = _sorted_unique(results_df, "risk_level")
    discrepancy_options = _sorted_unique(results_df, "discrepancy_type")
    status_options = _sorted_unique(results_df, "status")

    with st.sidebar:
        selected_risk_levels = risk_filter_placeholder.multiselect(
            "Risk level",
            options=risk_options,
            default=risk_options,
        )
        selected_discrepancy_types = discrepancy_filter_placeholder.multiselect(
            "Discrepancy type",
            options=discrepancy_options,
            default=discrepancy_options,
        )
        selected_statuses = status_filter_placeholder.multiselect(
            "Status",
            options=status_options,
            default=status_options,
        )

    filtered_df = results_df.copy()
    if selected_risk_levels:
        filtered_df = filtered_df[filtered_df["risk_level"].isin(selected_risk_levels)]
    if selected_discrepancy_types:
        filtered_df = filtered_df[filtered_df["discrepancy_type"].isin(selected_discrepancy_types)]
    if selected_statuses:
        filtered_df = filtered_df[filtered_df["status"].isin(selected_statuses)]

    _render_metrics(results_df)
    try:
        pdf_bytes = _build_pdf_bytes(results_df.to_dict(orient="records"))
        st.download_button(
            "Download PDF report",
            data=pdf_bytes,
            file_name="reconciliation_report.pdf",
            mime="application/pdf",
            use_container_width=False,
        )
    except RuntimeError as exc:
        st.warning(str(exc))
    st.subheader("Reconciliation Results")
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "confidence": st.column_config.NumberColumn(format="%.2f"),
            "risk_score": st.column_config.NumberColumn(format="%d"),
            "score_breakdown": st.column_config.JsonColumn("Score breakdown"),
        },
    )


def _render_metrics(results_df: pd.DataFrame) -> None:
    total_transactions = len(results_df)
    matched_count = int((results_df["status"] == "matched").sum())
    partial_count = int((results_df["status"] == "partial_match").sum())
    unmatched_count = int((results_df["status"] == "unmatched").sum())
    high_risk_count = int((results_df["risk_level"] == "high").sum())

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total transactions", total_transactions)
    col2.metric("Matched", matched_count)
    col3.metric("Partial matched", partial_count)
    col4.metric("Unmatched", unmatched_count)
    col5.metric("High risk", high_risk_count)


def _sorted_unique(dataframe: pd.DataFrame, column: str) -> list[str]:
    values = dataframe[column].dropna().astype(str).unique().tolist()
    return sorted(values)


def _load_uploaded_dataframe(uploaded_file) -> pd.DataFrame:
    suffix = uploaded_file.name.lower().rsplit(".", 1)[-1]
    if suffix == "csv":
        return pd.read_csv(uploaded_file)
    return pd.read_excel(uploaded_file)


def _build_pdf_bytes(results: list[dict[str, object]]) -> bytes:
    report_path = generate_pdf_report(results)
    return report_path.read_bytes()


if __name__ == "__main__":
    main()
