#!/usr/bin/env python
"""Run RAG evaluation and log metrics to MLflow.

This script is heavily commented for educational use.

Evaluation flow:
1. Build a small fixed question set.
2. Ask the local RAG pipeline for each question.
3. Try to compute RAGAS faithfulness/context recall.
4. If RAGAS cannot run (e.g., no evaluator API key), log proxy metrics.
5. Store params/metrics/artifacts in MLflow.

Example runs:
- CPU mode + local file MLflow store:
  python src/eval_ragas.py --disable_llm --mlflow_uri file:./mlruns

- Full mode with model generation:
  python src/eval_ragas.py --mlflow_uri http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import pandas as pd
from datasets import Dataset

from rag_chain import AUCensusRAGChain


def parse_args() -> argparse.Namespace:
    """Parse CLI configuration for evaluation and tracking."""

    parser = argparse.ArgumentParser(description="Evaluate AU Census RAG and log to MLflow.")
    parser.add_argument("--csv_path", type=Path, default=Path("data/wollongong_census.csv"))
    parser.add_argument("--index_dir", type=Path, default=Path("artifacts/faiss_index"))
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter_path", type=Path, default=Path("artifacts/lora_adapter"))
    parser.add_argument("--mlflow_uri", type=str, default="http://127.0.0.1:5000")
    parser.add_argument("--experiment", type=str, default="au-census-rag")
    parser.add_argument("--run_name", type=str, default="ragas_eval_local")
    parser.add_argument("--disable_llm", action="store_true", help="Disable answer generator for CPU evaluation.")
    return parser.parse_args()


def _avg_income_answer(df: pd.DataFrame, suburb: str, field: str, edu: str = "Bachelor") -> str:
    """Create deterministic ground truth label from the dataset itself."""

    filtered = df[
        (df["suburb"].str.lower() == suburb.lower())
        & (df["field_of_study"].str.lower() == field.lower())
        & (df["education_level"].str.lower() == edu.lower())
    ]
    if filtered.empty:
        return "No matching records"
    return f"AUD {filtered['weekly_income_aud'].mean():,.0f} weekly"


def build_eval_set(df: pd.DataFrame) -> List[Dict]:
    """Return fixed evaluation questions for consistent run-to-run comparison."""

    return [
        {
            "question": "Average income Wollongong CS grads?",
            "ground_truth": _avg_income_answer(df, suburb="Wollongong", field="Computer Science", edu="Bachelor"),
        },
        {
            "question": "What is the average weekly income for Engineering Bachelor residents in Dapto?",
            "ground_truth": _avg_income_answer(df, suburb="Dapto", field="Engineering", edu="Bachelor"),
        },
        {
            "question": "Average income for Health Bachelor in Fairy Meadow?",
            "ground_truth": _avg_income_answer(df, suburb="Fairy Meadow", field="Health", edu="Bachelor"),
        },
        {
            "question": "Average weekly income for Business Bachelor in Shellharbour?",
            "ground_truth": _avg_income_answer(df, suburb="Shellharbour", field="Business", edu="Bachelor"),
        },
        {
            "question": "Average weekly income for Science Bachelor in Warrawong?",
            "ground_truth": _avg_income_answer(df, suburb="Warrawong", field="Science", edu="Bachelor"),
        },
    ]


def _extract_numbers(text: str) -> List[str]:
    """Extract numbers from text for lightweight numeric overlap checks."""

    return re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")


def proxy_metrics(rows: List[Dict]) -> Dict[str, float]:
    """Fallback metrics when full RAGAS cannot execute.

    Proxy idea:
    - Faithfulness proxy: answer numbers appear in retrieved contexts.
    - Context recall proxy: ground truth numbers appear in retrieved contexts.

    This is not equivalent to official RAGAS but keeps the MLOps loop alive.
    """

    faithfulness_hits = 0
    recall_hits = 0

    for row in rows:
        contexts_joined = " ".join(row["contexts"])
        answer_numbers = _extract_numbers(row["answer"])
        gt_numbers = _extract_numbers(row["ground_truth"])

        if answer_numbers and any(n in contexts_joined for n in answer_numbers):
            faithfulness_hits += 1
        if gt_numbers and any(n in contexts_joined for n in gt_numbers):
            recall_hits += 1

    total = max(1, len(rows))
    return {
        "ragas_faithfulness_proxy": faithfulness_hits / total,
        "ragas_context_recall_proxy": recall_hits / total,
    }


def try_ragas(rows: List[Dict]) -> Tuple[Dict[str, float], str]:
    """Try official RAGAS metrics first; return error string on failure."""

    try:
        from ragas import evaluate
        from ragas.metrics import context_recall, faithfulness

        dataset = Dataset.from_list(rows)
        result = evaluate(dataset=dataset, metrics=[faithfulness, context_recall])
        df = result.to_pandas()

        metric_cols = [c for c in df.columns if c not in {"question", "answer", "contexts", "ground_truth"}]
        metrics = {f"ragas_{col}": float(df[col].mean()) for col in metric_cols}
        return metrics, ""
    except Exception as exc:  # pragma: no cover - depends on evaluator setup and keys
        return {}, str(exc)


def main() -> None:
    """Evaluation entrypoint."""

    args = parse_args()

    if not args.csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {args.csv_path}")

    # 1) Build evaluation set.
    df = pd.read_csv(args.csv_path)
    eval_items = build_eval_set(df)

    # 2) Load RAG chain using same runtime options as app/CLI.
    rag = AUCensusRAGChain(
        csv_path=args.csv_path,
        index_dir=args.index_dir,
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        disable_llm=args.disable_llm,
    )

    # 3) Collect predictions.
    rows: List[Dict] = []
    for item in eval_items:
        out = rag.query(item["question"])
        rows.append(
            {
                "question": item["question"],
                "answer": out.answer,
                "contexts": [s.get("snippet", "") for s in out.sources],
                "ground_truth": item["ground_truth"],
            }
        )

    # 4) Try official RAGAS and fall back to proxies if not possible.
    ragas_metrics, ragas_error = try_ragas(rows)
    if not ragas_metrics:
        ragas_metrics = proxy_metrics(rows)

    # 5) Log everything to MLflow.
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(
            {
                "csv_path": str(args.csv_path),
                "index_dir": str(args.index_dir),
                "base_model": args.base_model,
                "adapter_path": str(args.adapter_path),
                "disable_llm": args.disable_llm,
                "eval_samples": len(rows),
            }
        )
        for key, value in ragas_metrics.items():
            mlflow.log_metric(key, float(value))

        if ragas_error:
            mlflow.set_tag("ragas_error", ragas_error[:500])
            mlflow.set_tag("ragas_fallback", "proxy_metrics")
        else:
            mlflow.set_tag("ragas_fallback", "none")

        # Save per-question predictions as artifact for audit/debug.
        with tempfile.TemporaryDirectory() as tmp_dir:
            preds_path = Path(tmp_dir) / "eval_predictions.json"
            preds_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(preds_path), artifact_path="eval")

    print("Evaluation complete.")
    print(json.dumps(ragas_metrics, indent=2))
    if ragas_error:
        print("RAGAS warning:", ragas_error)


if __name__ == "__main__":
    main()