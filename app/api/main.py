from fastapi import FastAPI

from app.api.routes.reconcile import router as reconcile_router
from app.api.routes.upload import router as upload_router


app = FastAPI(title="AI Reconciliation System", version="0.1.0")
app.include_router(upload_router)
app.include_router(reconcile_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}

