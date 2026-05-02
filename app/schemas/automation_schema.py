from pydantic import BaseModel


class SimulationRequest(BaseModel):
    transaction_count: int = 50
    openai_model: str | None = None
    llm_provider: str = "heuristic"
    local_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    local_adapter_path: str | None = None
    enable_ai_review: bool = True
    enable_wandb: bool = True
    enable_fine_tuning: bool = False
    enable_local_training: bool = False
    local_training_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    local_training_epochs: int = 1
    local_training_batch_size: int = 1
    local_training_gradient_accumulation_steps: int = 4
    local_training_learning_rate: float = 2e-4
    local_training_max_seq_length: int = 1024
    fine_tune_base_model: str | None = None
    wait_for_fine_tuning: bool = False
    wandb_project: str = "ai-reconciliation-system"
    wandb_entity: str | None = None


class SimulationResponse(BaseModel):
    run_id: str
    metrics: dict[str, int | float | str]
    files: dict[str, str]
    ai_review_summary: str
    fine_tuning: dict[str, str | int | float | bool | None] | None = None
    local_training: dict[str, str | int | float | bool | None] | None = None
