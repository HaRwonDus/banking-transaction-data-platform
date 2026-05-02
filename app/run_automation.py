from __future__ import annotations

import argparse
import json

from app.services.automation_service import run_simulation_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reconciliation simulation automation.")
    parser.add_argument("--transaction-count", type=int, default=50)
    parser.add_argument("--openai-model", type=str, default=None)
    parser.add_argument("--llm-provider", type=str, default="heuristic", choices=["heuristic", "openai", "local_qwen"])
    parser.add_argument("--local-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--local-adapter-path", type=str, default=None)
    parser.add_argument("--disable-ai-review", action="store_true")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--enable-fine-tuning", action="store_true")
    parser.add_argument("--enable-local-training", action="store_true")
    parser.add_argument("--local-training-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--local-training-epochs", type=int, default=1)
    parser.add_argument("--local-training-batch-size", type=int, default=1)
    parser.add_argument("--local-training-gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--local-training-learning-rate", type=float, default=2e-4)
    parser.add_argument("--local-training-max-seq-length", type=int, default=1024)
    parser.add_argument("--fine-tune-base-model", type=str, default=None)
    parser.add_argument("--wait-for-fine-tuning", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="ai-reconciliation-system")
    parser.add_argument("--wandb-entity", type=str, default=None)
    args = parser.parse_args()

    result = run_simulation_pipeline(
        transaction_count=args.transaction_count,
        openai_model=args.openai_model,
        llm_provider=args.llm_provider,
        local_model=args.local_model,
        local_adapter_path=args.local_adapter_path,
        enable_ai_review=not args.disable_ai_review,
        enable_wandb=not args.disable_wandb,
        enable_fine_tuning=args.enable_fine_tuning,
        enable_local_training=args.enable_local_training,
        local_training_model=args.local_training_model,
        local_training_epochs=args.local_training_epochs,
        local_training_batch_size=args.local_training_batch_size,
        local_training_gradient_accumulation_steps=args.local_training_gradient_accumulation_steps,
        local_training_learning_rate=args.local_training_learning_rate,
        local_training_max_seq_length=args.local_training_max_seq_length,
        fine_tune_base_model=args.fine_tune_base_model,
        wait_for_fine_tuning=args.wait_for_fine_tuning,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
