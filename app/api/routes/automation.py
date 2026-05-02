from fastapi import APIRouter, HTTPException

from app.schemas.automation_schema import SimulationRequest, SimulationResponse
from app.services.automation_service import run_simulation_pipeline


router = APIRouter(prefix="/automation", tags=["automation"])


@router.post("/simulate", response_model=SimulationResponse)
def simulate_reconciliation(request: SimulationRequest) -> SimulationResponse:
    try:
        result = run_simulation_pipeline(
            transaction_count=request.transaction_count,
            openai_model=request.openai_model,
            llm_provider=request.llm_provider,
            local_model=request.local_model,
            local_adapter_path=request.local_adapter_path,
            enable_ai_review=request.enable_ai_review,
            enable_wandb=request.enable_wandb,
            enable_fine_tuning=request.enable_fine_tuning,
            enable_local_training=request.enable_local_training,
            local_training_model=request.local_training_model,
            local_training_epochs=request.local_training_epochs,
            local_training_batch_size=request.local_training_batch_size,
            local_training_gradient_accumulation_steps=request.local_training_gradient_accumulation_steps,
            local_training_learning_rate=request.local_training_learning_rate,
            local_training_max_seq_length=request.local_training_max_seq_length,
            fine_tune_base_model=request.fine_tune_base_model,
            wait_for_fine_tuning=request.wait_for_fine_tuning,
            wandb_project=request.wandb_project,
            wandb_entity=request.wandb_entity,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Automation pipeline failed: {exc}") from exc

    return SimulationResponse(**result)
