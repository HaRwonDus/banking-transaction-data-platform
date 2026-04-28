# AI Reconciliation System

## Description
System for reconciling bank statements and internal transaction ledgers using rule-based matching, fuzzy matching, discrepancy detection and risk scoring.

## Features
- CSV upload
- Data normalization
- Exact matching
- Fuzzy transaction matching
- Discrepancy classification
- Risk scoring
- Human-readable explanations
- Streamlit dashboard

## Tech Stack
- Python
- FastAPI
- Pandas
- RapidFuzz
- Streamlit
- Pytest

## How to run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
uvicorn app.api.main:app --reload
streamlit run dashboard/streamlit_app.py
```

## Project Structure
```text
ai-reconciliation-system/
├── app/
├── dashboard/
├── data/
├── tests/
├── requirements.txt
└── README.md
```

