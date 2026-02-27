#!/usr/bin/env python
"""LoRA fine-tuning script for AU Census Q&A on RunPod GPU.

Run example:
python src/finetune_lora.py --max_steps 60 --push_to_hub
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi

SYSTEM_PROMPT = (
    "You are an assistant for Australian Census 2021 analytics. "
    "Answer with concise numeric evidence in AUD and mention NSW/Wollongong context when relevant."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Llama3.2-1B LoRA on census synthetic data.")
    parser.add_argument("--data_path", type=Path, default=Path("data/wollongong_census.csv"))
    parser.add_argument("--model_name", type=str, default="unsloth/Llama-3.2-1B-Instruct")
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/lora_adapter"))
    parser.add_argument("--max_steps", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf_repo", type=str, default="MrRex1122/au-census-rag-llama")
    parser.add_argument("--push_to_hub", action="store_true")
    return parser.parse_args()


def format_instruction(question: str, answer: str) -> str:
    return (
        "<s>[INST] <<SYS>>\n"
        f"{SYSTEM_PROMPT}\n"
        "<</SYS>>\n\n"
        f"{question} [/INST] {answer}</s>"
    )


def build_training_examples(df: pd.DataFrame) -> List[dict]:
    rows: List[dict] = []

    grouped = (
        df.groupby(["suburb", "field_of_study", "education_level"], dropna=False)["weekly_income_aud"]
        .agg(["mean", "count"])
        .reset_index()
    )

    for _, item in grouped.iterrows():
        suburb = str(item["suburb"])
        field = str(item["field_of_study"])
        edu = str(item["education_level"])
        avg_income = float(item["mean"])
        count = int(item["count"])

        q1 = f"What is the average weekly income for {field} {edu} residents in {suburb}, NSW?"
        a1 = (
            f"In the synthetic Census 2021 subset, {field} {edu} residents in {suburb}, NSW "
            f"average about AUD {avg_income:,.0f} per week across {count} records."
        )
        rows.append({"text": format_instruction(q1, a1)})

        q2 = f"Give a short income snapshot for {field} graduates in {suburb}."
        a2 = (
            f"Snapshot: {field} graduates in {suburb} show mean weekly income around "
            f"AUD {avg_income:,.0f} in this dataset (n={count})."
        )
        rows.append({"text": format_instruction(q2, a2)})

    # Add direct row-level supervision for diversity.
    sampled = df.sample(min(400, len(df)), random_state=42)
    for _, row in sampled.iterrows():
        q = (
            f"Summarize this resident profile: suburb={row['suburb']}, age={int(row['age'])}, "
            f"education={row['education_level']}, field={row['field_of_study']}."
        )
        a = (
            f"Resident from {row['suburb']}, NSW, age {int(row['age'])}, education {row['education_level']} "
            f"in {row['field_of_study']}, weekly income AUD {float(row['weekly_income_aud']):,.0f}."
        )
        rows.append({"text": format_instruction(q, a)})

    return rows


def push_adapter_to_hf(local_dir: Path, repo_id: str) -> None:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required to push adapter to Hugging Face.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type="model")


def main() -> None:
    args = parse_args()

    try:
        from unsloth import FastLanguageModel, is_bfloat16_supported
    except Exception as exc:  # pragma: no cover - depends on RunPod environment
        raise RuntimeError(
            "Unsloth is required for this script. Run on Linux GPU (RunPod) with requirements installed."
        ) from exc

    from transformers import TrainingArguments
    from trl import SFTTrainer

    if not args.data_path.exists():
        raise FileNotFoundError(f"Data file not found: {args.data_path}")

    df = pd.read_csv(args.data_path)
    examples = build_training_examples(df)
    dataset = Dataset.from_list(examples)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    max_seq_length = 1024
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        warmup_steps=5,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=args.seed,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=True,
        args=training_args,
    )

    train_result = trainer.train()

    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    metadata = {
        "model_name": args.model_name,
        "max_steps": args.max_steps,
        "train_samples": len(dataset),
        "train_loss": float(train_result.training_loss),
    }
    (args.output_dir / "train_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if args.push_to_hub:
        push_adapter_to_hf(args.output_dir, args.hf_repo)
        print(f"Adapter pushed to https://huggingface.co/{args.hf_repo}")

    print(f"Saved LoRA adapter to: {args.output_dir}")


if __name__ == "__main__":
    main()