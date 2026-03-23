from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from app.core.model import Transformer
from app.schemas import PredictionRequest, TaskType


class MultitaskTransformerService:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = "custom-multitask-transformer"
        self.max_source_length = 64
        self.tokenizer_name = os.getenv("TOKENIZER_NAME", "t5-small")
        self.weights_path = self._resolve_weights_path()
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        self.model = self._load_model()

    def _resolve_weights_path(self) -> Path:
        configured = os.getenv("MODEL_WEIGHTS_PATH")
        if configured:
            return Path(configured).resolve()
        return Path(__file__).resolve().parents[3] / "multitask_transformer.pth"

    def _load_model(self) -> Transformer:
        checkpoint: dict[str, Any] = torch.load(self.weights_path, map_location=self.device)
        config = checkpoint["config"]
        model = Transformer(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            heads=config["heads"],
            layers=config["layers"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model

    def build_prompt(self, payload: PredictionRequest) -> str:
        if payload.task == TaskType.translation:
            return f"translate English to French: {payload.text.strip()}"
        if payload.task == TaskType.summarization:
            return f"summarize: {payload.text.strip()}"
        context = (payload.context or "").strip()
        return f"question: {payload.text.strip()} context: {context}"

    @torch.inference_mode()
    def predict(self, payload: PredictionRequest) -> tuple[str, str]:
        prompt = self.build_prompt(payload)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_source_length,
        )
        src_ids = encoded["input_ids"].to(self.device)
        src_mask = encoded["attention_mask"].to(self.device)
        tgt = torch.tensor([[self.tokenizer.pad_token_id]], device=self.device)

        eos_token_id = self.tokenizer.eos_token_id

        for _ in range(payload.max_new_tokens):
            out = self.model(src_ids, tgt, src_mask)
            logits = out[:, -1, :] / payload.temperature
            probs = torch.softmax(logits, dim=-1)

            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            mask = cumulative_probs > payload.top_p
            mask[:, 1:] = mask[:, :-1].clone()
            mask[:, 0] = False

            sorted_probs[mask] = 0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

            next_token = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_indices.gather(-1, next_token)
            tgt = torch.cat([tgt, next_token], dim=1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        decoded = self.tokenizer.decode(tgt[0], skip_special_tokens=True).strip()
        return prompt, decoded


@lru_cache(maxsize=1)
def get_service() -> MultitaskTransformerService:
    return MultitaskTransformerService()
