# AI Reconciliation System

## Description
System for reconciling bank statements and internal transaction ledgers using rule-based matching, fuzzy matching, discrepancy detection and risk scoring.

## Features
- CSV upload
- XLSX upload
- Data normalization
- Exact matching
- Fuzzy transaction matching
- Discrepancy classification
- Risk scoring
- Anomaly detection with IsolationForest
- Human-readable explanations
- PDF reconciliation report export
- Streamlit dashboard

## Tech Stack
- Python
- FastAPI
- Pandas
- RapidFuzz
- Scikit-learn
- Streamlit
- Pytest

## How to run
```bash
poetry install
poetry run pytest
poetry run uvicorn app.api.main:app --reload
poetry run streamlit run dashboard/streamlit_app.py
```

## Docker
```bash
docker compose up --build
```

## Project Structure
```text
ai-reconciliation-system/
├── app/
├── dashboard/
├── data/
├── tests/
├── .github/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

## API
- `POST /upload` uploads two CSV/XLSX files into `data/raw/`
- `POST /reconcile` uploads two CSV/XLSX files and returns reconciliation results as JSON
- `POST /reconcile/report` uploads two CSV/XLSX files and returns a PDF reconciliation report

## Dashboard
- Upload `bank_statement.csv` / `.xlsx` and `internal_ledger.csv` / `.xlsx`
- Click `Run reconciliation`
- Review filters by `risk_level`, `discrepancy_type`, and `status`
- Use summary metrics to monitor matched, partial matched, unmatched, and high-risk transactions
- Download a generated PDF report from the dashboard

## CI
- GitHub Actions runs `pytest` on every push and pull request
