from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import settings
from app.schemas.reconciliation_schema import ReconciliationResult
from app.services.report_service import generate_pdf_report
from app.services.reconciliation_service import reconcile
from app.api.routes.upload import _save_upload


router = APIRouter(prefix="/reconcile", tags=["reconciliation"])


@router.post("", response_model=list[ReconciliationResult])
async def reconcile_transactions(
    bank: UploadFile = File(...),
    ledger: UploadFile = File(...),
) -> list[ReconciliationResult]:
    if not _is_supported_upload(bank) or not _is_supported_upload(ledger):
        raise HTTPException(status_code=400, detail="Both uploaded files must be in CSV or XLSX format.")

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    bank_path = settings.raw_data_dir / f"{uuid4()}_{bank.filename}"
    ledger_path = settings.raw_data_dir / f"{uuid4()}_{ledger.filename}"

    await _save_upload(bank, bank_path)
    await _save_upload(ledger, ledger_path)

    try:
        results = reconcile(bank_path, ledger_path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to reconcile uploaded files.") from exc
    finally:
        _cleanup_file(bank_path)
        _cleanup_file(ledger_path)

    return [ReconciliationResult(**result) for result in results]


@router.post("/report")
async def reconcile_report(
    bank: UploadFile = File(...),
    ledger: UploadFile = File(...),
) -> FileResponse:
    if not _is_supported_upload(bank) or not _is_supported_upload(ledger):
        raise HTTPException(status_code=400, detail="Both uploaded files must be in CSV or XLSX format.")

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    bank_path = settings.raw_data_dir / f"{uuid4()}_{bank.filename}"
    ledger_path = settings.raw_data_dir / f"{uuid4()}_{ledger.filename}"

    await _save_upload(bank, bank_path)
    await _save_upload(ledger, ledger_path)

    try:
        results = reconcile(bank_path, ledger_path)
        report_path = generate_pdf_report(results)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to generate reconciliation report.") from exc
    finally:
        _cleanup_file(bank_path)
        _cleanup_file(ledger_path)

    return FileResponse(
        path=report_path,
        media_type="application/pdf",
        filename=report_path.name,
    )


def _is_supported_upload(upload: UploadFile) -> bool:
    return bool(upload.filename and upload.filename.lower().endswith((".csv", ".xlsx")))


def _cleanup_file(path: Path) -> None:
    if path.exists():
        path.unlink()
