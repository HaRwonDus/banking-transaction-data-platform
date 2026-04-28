from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, UploadFile

from app.core.config import settings


router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("")
async def upload_files(
    bank: UploadFile = File(...),
    ledger: UploadFile = File(...),
) -> dict[str, str]:
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    bank_path = settings.raw_data_dir / f"{uuid4()}_{bank.filename}"
    ledger_path = settings.raw_data_dir / f"{uuid4()}_{ledger.filename}"

    await _save_upload(bank, bank_path)
    await _save_upload(ledger, ledger_path)

    return {
        "message": "Files uploaded successfully.",
        "bank_file": str(bank_path),
        "ledger_file": str(ledger_path),
    }


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    content = await upload.read()
    destination.write_bytes(content)

