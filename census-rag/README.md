# AU Census RAG Analyzer

End-to-end educational project for UOW-ready portfolio proof:
- RAG over AU Census-style data (Wollongong/NSW focus)
- Streamlit dashboard
- LoRA fine-tuning (RunPod GPU)
- Evaluation (RAGAS + fallback proxies)
- Experiment tracking (MLflow)

This repository is intentionally written with many comments and examples to be easy to study.

## 1. What You Learn
- How to convert tabular census rows into retrievable text documents.
- How to combine BM25 + FAISS in a hybrid retriever.
- How to add deterministic numeric answering for stable analytics.
- How to fine-tune Llama 3.2 1B with LoRA adapters.
- How to log runs and metrics in MLflow.

## 2. Project Structure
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

## 3. Install
```bash
cd census-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Local CPU Workflow (Recommended First)
### 4.1 Query RAG directly
```bash
python src/rag_chain.py --question "Avg income Wollongong CS grads?" --no_llm
```

Expected style of output:
```text
ANSWER
Average weekly income is about AUD ... based on ... records ...

SOURCES
1. row_id=...
2. row_id=...
```

### 4.2 Run evaluation and log to MLflow
```bash
python src/eval_ragas.py --disable_llm --mlflow_uri file:./mlruns
```

If evaluator API keys are missing, script falls back to proxy metrics and still logs a valid MLflow run.

### 4.3 Open MLflow UI
Linux/macOS:
```bash
bash run_mlflow.sh
```
Windows PowerShell:
```powershell
python -m mlflow ui --host 127.0.0.1 --port 5000
```
Open: `http://127.0.0.1:5000`

### 4.4 Launch Streamlit dashboard
```bash
python -m streamlit run streamlit_app.py
```
Open: `http://localhost:8501`

More ready-to-run prompt examples:
- `examples/queries_and_outputs.md`

## 5. Example Questions (Copy/Paste)
- `Avg income Wollongong CS grads?`
- `Average weekly income for Engineering Bachelor residents in Dapto?`
- `Average income for Health Bachelor in Fairy Meadow?`
- `Compare average weekly income for Business in Shellharbour vs Wollongong`
- `Show income trend by suburb for Science graduates`

## 6. RunPod GPU Workflow (Fine-Tune Only)
Use GPU for `src/finetune_lora.py` only.

```bash
cd census-rag
export HF_TOKEN=hf_xxx
python src/finetune_lora.py \
  --data_path data/wollongong_census.csv \
  --max_steps 60 \
  --output_dir artifacts/lora_adapter \
  --hf_repo MrRex1122/au-census-rag-llama \
  --push_to_hub
```

After success:
- Adapter is saved in `artifacts/lora_adapter`
- Optional push target: `https://huggingface.co/MrRex1122/au-census-rag-llama`

## 7. Docker (Streamlit)
```bash
docker build -t au-census-rag .
docker run -p 8501:8501 au-census-rag
```

## 8. File-by-File Learning Guide
### `src/rag_chain.py`
- Builds searchable docs from CSV rows.
- Creates FAISS index and BM25 retriever.
- Uses weighted ensemble retrieval.
- Supports deterministic numeric answer path (good for income questions).
- Optionally loads base model + LoRA adapter.

### `src/eval_ragas.py`
- Defines fixed evaluation question set.
- Computes predictions with the same RAG chain as app.
- Tries official RAGAS metrics first.
- Falls back to proxy metrics when evaluator backend is unavailable.
- Logs params/metrics/artifacts to MLflow.

### `src/finetune_lora.py`
- Converts dataframe rows and aggregates into instruction samples.
- Fine-tunes LoRA adapters with Unsloth + TRL.
- Saves adapter and metadata.
- Optionally pushes to Hugging Face Hub.

### `streamlit_app.py`
- Caches RAG object for fast reruns.
- Provides chat UI + Plotly chart + source snippets.
- Includes CPU mode toggle for lightweight local use.

## 9. Metrics Target
| Metric | Target |
|---|---:|
| RAGAS Faithfulness | 0.85+ |
| RAGAS Context Recall | 0.85+ |

Use MLflow runs as the source of truth.

## 10. Resume "Gaps Filled" Statement
This project demonstrates practical skills in:
- LoRA fine-tuning and adapter publishing
- Hybrid RAG design and retrieval debugging
- Evaluation with RAGAS and fallback strategy
- MLOps experiment tracking with MLflow

## 11. Important Compatibility Note
`langchain4j` is Java-only and not available on PyPI.
This repo implements the same workflow pattern using Python LangChain components so everything runs in VS Code.

## 12. Next Upgrade (Real ABS Data)
Current dataset is synthetic for rapid development.
Next step:
1. Add real ABS Census tables.
2. Normalize field names and geographic joins.
3. Re-run eval and compare synthetic vs real-data performance.
