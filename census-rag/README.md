# AU Census RAG Analyzer

End-to-end pet project for UOW resume proof: AU Census 2021 RAG chatbot + dashboard with LoRA fine-tuning, MLflow experiment tracking, and RAGAS evaluation.

## Why this project
This repo is designed to close practical gaps in:
- LangChain-style RAG engineering (LangChain4j-equivalent flow implemented in Python)
- LLM fine-tuning with LoRA/PEFT on GPU
- MLOps workflow with MLflow
- Retrieval QA evaluation with RAGAS

## Features
- Streamlit dashboard for interactive census Q&A and charts
- Hybrid retrieval: FAISS dense + BM25 sparse
- LoRA fine-tune script for `Llama-3.2-1B-Instruct` (RunPod GPU)
- Evaluation pipeline that logs RAGAS metrics (or proxy fallback) to MLflow
- Synthetic `Wollongong/NSW` census-like dataset (1000 rows)

## Repo Structure
```text
census-rag/
  data/
    wollongong_census.csv
  src/
    finetune_lora.py
    rag_chain.py
    eval_ragas.py
  artifacts/
  requirements.txt
  streamlit_app.py
  Dockerfile
  run_mlflow.sh
  README.md
```

## Setup
```bash
cd census-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Local CPU Workflow (RAG + Eval + UI)
1. Build/query RAG chain:
```bash
python src/rag_chain.py --question "Avg income Wollongong CS grads?" --no_llm
```

2. Start MLflow UI:
```bash
bash run_mlflow.sh
# open http://127.0.0.1:5000
```
Windows PowerShell alternative:
```powershell
python -m mlflow ui --host 127.0.0.1 --port 5000
```

3. Run evaluation:
```bash
python src/eval_ragas.py --disable_llm
```
If no evaluator API key is configured, the script automatically logs proxy metrics and still records the run in MLflow.

4. Launch Streamlit:
```bash
streamlit run streamlit_app.py
# open http://localhost:8501
```

## RunPod GPU Workflow (LoRA fine-tune only)
```bash
python src/finetune_lora.py \
  --data_path data/wollongong_census.csv \
  --max_steps 60 \
  --output_dir artifacts/lora_adapter \
  --hf_repo MrRex1122/au-census-rag-llama \
  --push_to_hub
```

Environment variable needed for HF push:
```bash
export HF_TOKEN=hf_xxx
```

## Docker (Streamlit)
```bash
docker build -t au-census-rag .
docker run -p 8501:8501 au-census-rag
```

## Metrics Snapshot
Target benchmark after LoRA tuning and prompt/retrieval refinement:

| Metric | Target |
|---|---:|
| RAGAS Faithfulness | 0.85+ |
| RAGAS Context Recall | 0.85+ |

Use `src/eval_ragas.py` + MLflow runs as the source of truth.

## Demo
- Video walkthrough: `TODO: add Loom/YouTube link`
- Example query: `Avg income Wollongong CS grads?`

## Data Notes
- Current dataset is synthetic and AU-themed for rapid prototyping.
- Next step: integrate real ABS Census tables and map field/region joins.

## Important Compatibility Note
`langchain4j` is Java-only and is not available as a PyPI package.
This repo implements the same hybrid RAG pattern using Python LangChain modules to keep the project fully runnable in VS Code.
