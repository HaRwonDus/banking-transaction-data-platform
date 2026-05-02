from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LocalInferenceConfig:
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter_path: str | None = None
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9


class LocalQwenInferenceEngine:
    def __init__(self, config: LocalInferenceConfig) -> None:
        torch, transformers, peft = _load_local_inference_dependencies()
        self._torch = torch
        self._transformers = transformers
        self._peft = peft
        self.config = config

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            config.base_model_name,
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = _resolve_torch_dtype(torch)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )

        if config.adapter_path:
            adapter_dir = Path(config.adapter_path)
            if adapter_dir.exists():
                model = peft.PeftModel.from_pretrained(model, str(adapter_dir))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device)
        self.model.eval()

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = _format_messages_for_inference(messages, self.tokenizer)
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}

        with self._torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.temperature > 0,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]
        completion_tokens = generated[0][prompt_length:]
        return self.tokenizer.decode(completion_tokens, skip_special_tokens=True).strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def extract_json_array(text: str) -> list[dict[str, Any]] | None:
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError:
            return None


def build_local_qwen_engine(
    model_name: str,
    adapter_path: str | None = None,
    max_new_tokens: int = 256,
) -> LocalQwenInferenceEngine:
    return LocalQwenInferenceEngine(
        LocalInferenceConfig(
            base_model_name=model_name,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
        )
    )


def _format_messages_for_inference(messages: list[dict[str, Any]], tokenizer) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).upper()
        content = str(message.get("content", ""))
        parts.append(f"{role}: {content}")
    parts.append("ASSISTANT:")
    return "\n".join(parts)


def _resolve_torch_dtype(torch_module):
    if torch_module.cuda.is_available() and torch_module.cuda.is_bf16_supported():
        return torch_module.bfloat16
    if torch_module.cuda.is_available():
        return torch_module.float16
    return torch_module.float32


def _load_local_inference_dependencies():
    try:
        import torch
        import transformers
        import peft
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Local inference requires torch, transformers, and peft. "
            "Install the local training dependency group first."
        ) from exc
    return torch, transformers, peft
