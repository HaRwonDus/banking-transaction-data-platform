from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class LocalTrainingConfig:
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir: str = "data/processed/local_training/latest"
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    logging_steps: int = 5
    save_steps: int = 25
    eval_steps: int = 25
    max_seq_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    seed: int = 42


def run_local_qwen_training(
    train_jsonl_path: str | Path,
    validation_jsonl_path: str | Path | None,
    config: LocalTrainingConfig,
    wandb_logger=None,
) -> dict[str, Any]:
    torch, transformers, peft = _load_training_dependencies()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_examples = _load_jsonl(train_jsonl_path)
    validation_examples = _load_jsonl(validation_jsonl_path) if validation_jsonl_path else []

    transformers.set_seed(config.seed)

    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    torch_dtype = _resolve_torch_dtype(torch)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.base_model_name,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    lora_config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        inference_mode=False,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
    )
    model = peft.get_peft_model(model, lora_config)

    train_dataset = JsonlConversationDataset(
        examples=train_examples,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
    )
    eval_dataset = (
        JsonlConversationDataset(
            examples=validation_examples,
            tokenizer=tokenizer,
            max_seq_length=config.max_seq_length,
        )
        if validation_examples
        else None
    )

    training_args = transformers.TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        load_best_model_at_end=False,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        report_to=[],
    )

    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=transformers.default_data_collator,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if eval_dataset is not None else {}

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    training_summary = {
        "base_model_name": config.base_model_name,
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_metrics": _to_jsonable(train_result.metrics),
        "eval_metrics": _to_jsonable(eval_metrics),
        "config": _to_jsonable(asdict(config)),
        "adapter_dir": str(adapter_dir),
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(training_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if wandb_logger is not None:
        for log_record in trainer.state.log_history:
            numeric_metrics = {
                f"local_train/{key}": value
                for key, value in log_record.items()
                if isinstance(value, (int, float))
            }
            if numeric_metrics:
                wandb_logger.log_metrics(numeric_metrics)
        wandb_logger.log_artifact_file(summary_path, f"{output_dir.name}_local_training_summary", "training-summary")
        wandb_logger.log_artifact_directory(adapter_dir, f"{output_dir.name}_adapter", "model-adapter")

    return {
        "status": "completed",
        "base_model_name": config.base_model_name,
        "adapter_dir": str(adapter_dir),
        "summary_path": str(summary_path),
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_loss": float(train_result.metrics.get("train_loss", 0.0)),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)) if eval_metrics else None,
        "global_step": int(train_result.metrics.get("global_step", trainer.state.global_step)),
    }


class JsonlConversationDataset:
    def __init__(self, examples: list[dict[str, Any]], tokenizer, max_seq_length: int) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        messages = self.examples[index].get("messages", [])
        text = format_messages_for_training(messages, self.tokenizer)
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            padding="max_length",
            return_tensors=None,
        )
        encoded["labels"] = list(encoded["input_ids"])
        return encoded


def format_messages_for_training(messages: list[dict[str, Any]], tokenizer) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).upper()
        content = str(message.get("content", ""))
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _load_jsonl(file_path: str | Path | None) -> list[dict[str, Any]]:
    if file_path is None:
        return []
    path = Path(file_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _resolve_torch_dtype(torch_module):
    if torch_module.cuda.is_available() and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    if torch_module.cuda.is_available():
        return torch_module.float16
    return torch_module.float32


def _load_training_dependencies():
    try:
        import torch
        import transformers
        import peft
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Local training requires torch, transformers, and peft. "
            "Install the local training dependency group first."
        ) from exc
    return torch, transformers, peft


def _to_jsonable(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {key: _to_jsonable(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [_to_jsonable(value) for value in payload]
    if hasattr(payload, "item"):
        try:
            return payload.item()
        except Exception:
            return str(payload)
    return payload
