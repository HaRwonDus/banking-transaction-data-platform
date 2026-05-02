# AI Reconciliation System

## Description
System for reconciling bank statements and internal transaction ledgers using rule-based matching, fuzzy matching, discrepancy detection, anomaly scoring, AI review, and automation pipelines.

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
- Synthetic simulation automation
- AI review with optional OpenAI integration
- W&B metrics and artifact logging
- Fine-tuning dataset export and OpenAI fine-tuning job orchestration
- Local Qwen provider via Transformers for synthetic generation and AI review
- Streamlit dashboard

## Tech Stack
- Python
- FastAPI
- Pandas
- RapidFuzz
- Scikit-learn
- OpenAI API
- Transformers / Qwen / PEFT
- Weights & Biases
- Streamlit
- Pytest

## How to run
```bash
poetry install
poetry run pytest
poetry run uvicorn app.api.main:app --reload
poetry run streamlit run dashboard/streamlit_app.py
poetry run python -m app.run_automation --transaction-count 50 --disable-wandb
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
- `POST /automation/simulate` runs synthetic dataset generation, reconciliation, AI review, CSV export, PDF export, and optional W&B logging

## Dashboard
- Upload `bank_statement.csv` / `.xlsx` and `internal_ledger.csv` / `.xlsx`
- Click `Run reconciliation`
- Review filters by `risk_level`, `discrepancy_type`, and `status`
- Use summary metrics to monitor matched, partial matched, unmatched, and high-risk transactions
- Download a generated PDF report from the dashboard

## Automation Pipeline
- Generates synthetic bank and ledger datasets
- Runs reconciliation on generated data
- Sends the results to an AI reviewer when `openai_model` is provided and `OPENAI_API_KEY` is set
- Can use local Qwen through `transformers` for synthetic generation and AI review
- Exports reviewed reconciliation results and a fine-tuning-ready CSV dataset
- Logs metrics and artifacts to W&B when `wandb` is enabled and credentials are configured

### OpenAI CLI example
```bash
poetry run python -m app.run_automation --transaction-count 100 --openai-model gpt-4.1-mini
```

### Local Qwen example
```bash
poetry install --with dev,local_train

poetry run python -m app.run_automation --transaction-count 100 --llm-provider local_qwen --local-model Qwen/Qwen2.5-0.5B-Instruct --disable-wandb
```

### Local Qwen training example
```bash
poetry install --with dev,local_train

poetry run python -m app.run_automation \
  --transaction-count 100 \
  --llm-provider local_qwen \
  --local-model Qwen/Qwen2.5-0.5B-Instruct \
  --enable-local-training \
  --local-training-model Qwen/Qwen2.5-0.5B-Instruct \
  --local-training-epochs 1 \
  --local-training-batch-size 1
```

### OpenAI fine-tuning example
```bash
poetry run python -m app.run_automation --transaction-count 200 --openai-model gpt-4.1-mini --enable-fine-tuning --fine-tune-base-model gpt-4.1-mini
```

This pipeline now:
- exports `train_fine_tuning.jsonl`
- optionally exports `validation_fine_tuning.jsonl`
- uploads the JSONL files to OpenAI with `purpose="fine-tune"`
- creates a fine-tuning job
- can poll job status and checkpoint metrics when `--wait-for-fine-tuning` is provided
- logs available fine-tuning metrics to W&B
- can also run local LoRA training for Qwen through `transformers + peft`

### Environment variables
```bash
OPENAI_API_KEY=your_openai_api_key
WANDB_API_KEY=your_wandb_api_key
```

For local Qwen, the default base model in this project is `Qwen/Qwen2.5-0.5B-Instruct`. You can also pass `--local-adapter-path` to run inference through a trained LoRA adapter.

## OpenAI Fine-tuning Notes
- Training data is exported as JSONL in chat-style `messages` format.
- OpenAI fine-tuning requires `.jsonl` files uploaded with purpose `fine-tune`.
- The implementation supports supervised fine-tuning orchestration and checkpoint metric polling.
- You should pass a fine-tunable base model explicitly via `--fine-tune-base-model`.

## Local Qwen Mode
- `llm_provider=local_qwen` uses direct `transformers` inference.
- In this mode, Qwen can generate richer synthetic reconciliation scenarios and produce AI review summaries locally.
- If `enable_fine_tuning=true` together with `llm_provider=local_qwen`, the project prepares local train/validation JSONL artifacts and logs them to W&B, but skips managed OpenAI fine-tuning job creation.
- If `--local-adapter-path` is provided, local inference can run through a previously trained LoRA adapter.

## Local Qwen Training
- Local training uses `transformers`, `torch`, `peft`, and `accelerate`.
- Install the optional Poetry dependency group with `poetry install --with dev,local_train`.
- The current implementation performs LoRA-based supervised fine-tuning on the generated JSONL chat dataset.
- Adapter artifacts and `training_summary.json` are saved under `data/processed/automation/<run_id>/local_training/`.
- Training metrics are forwarded into the active W&B run when W&B is enabled.

## CI
- GitHub Actions runs `pytest` on every push and pull request
