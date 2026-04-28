from fastapi import APIRouter


router = APIRouter(prefix="/reconcile", tags=["reconciliation"])


@router.post("")
def reconcile_stub() -> dict[str, str]:
    return {"message": "Reconciliation pipeline will be implemented in the next checkpoint."}

