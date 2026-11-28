"""LoRA / QLoRA supervised fine-tuning with Hugging Face TRL (needs a GPU).

uv sync --group train
uv run python -m domainllm.train.sft --base Qwen/Qwen2.5-1.5B-Instruct --out runs/lora
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoraConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    load_in_4bit: bool = True

    def validate(self) -> None:
        if self.rank <= 0 or self.alpha <= 0 or not 0 <= self.dropout < 1:
            raise ValueError("invalid LoRA hyper-parameters")
        if not 0 < self.learning_rate < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("invalid training hyper-parameters")


def train(
    base_model: str, train_file: Path, out_dir: Path, cfg: LoraConfig = LoraConfig()
) -> None:  # pragma: no cover - requires GPU stack
    cfg.validate()
    import torch
    from datasets import load_dataset
    from peft import LoraConfig as PeftLoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )
        if cfg.load_in_4bit
        else None
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=quant, device_map="auto"
    )
    peft_cfg = PeftLoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=load_dataset("json", data_files=str(train_file), split="train"),
        peft_config=peft_cfg,
        args=SFTConfig(
            output_dir=str(out_dir),
            num_train_epochs=cfg.epochs,
            per_device_train_batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            logging_steps=10,
            save_strategy="epoch",
        ),
    )
    trainer.train()
    trainer.save_model(str(out_dir))


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--train-file", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/lora"))
    args = parser.parse_args()
    train(args.base, args.train_file, args.out)


if __name__ == "__main__":  # pragma: no cover
    main()
