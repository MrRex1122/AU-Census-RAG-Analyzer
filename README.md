# AU Census RAG Analyzer

Educational RAG and ML experimentation project focused on Australian Census-style analytics for Wollongong and NSW.

> **Data and results:** The current dataset is **synthetic**, not an official Australian Bureau of Statistics Census extract. RAGAS faithfulness and context-recall numbers documented below are **targets**, not measured achievements. See the evaluation logs for actual results.

## What it explores

- Hybrid retrieval using **BM25 + FAISS**.
- Deterministic numeric answering for tabular analysis rather than forcing the LLM to calculate every aggregate.
- Optional **Llama 3.2 1B LoRA** fine-tuning experiments.
- **MLflow** tracking and **RAGAS** evaluation with documented fallback proxy metrics.
- A **Streamlit** interface and Docker setup.

## Get started

The runnable Python application, setup instructions, source tree, and usage examples live in [`census-rag/`](census-rag/).

**[Read the complete setup and technical documentation →](census-rag/README.md)**

For a portfolio review, start with [the retrieval/answering implementation](census-rag/src/rag_chain.py) and [evaluation code](census-rag/src/eval_ragas.py).

## Scope

This is a learning and demonstration project, not a deployed ABS data product. Switching to real ABS tables, verifying geographic joins, and reporting measured evaluation metrics are future work.
