#!/usr/bin/env python
"""Hybrid RAG chain for AU Census queries.

This file is intentionally heavily commented for learning.

Architecture (LangChain4j-style, implemented in Python):
1. Load tabular census CSV.
2. Convert each row into a text document with metadata.
3. Build hybrid retriever:
   - Sparse BM25 (keyword relevance)
   - Dense FAISS (semantic relevance)
4. Optionally load base LLM + LoRA adapter for answer generation.
5. Return answer + source rows + chart dataframe.

CLI examples:
- CPU-only deterministic analytics mode:
  python src/rag_chain.py --question "Avg income Wollongong CS grads?" --no_llm

- With model generation enabled:
  python src/rag_chain.py --question "What is average income for Engineering graduates in Dapto?"

- Custom data/index paths:
  python src/rag_chain.py --question "Average income in Shellharbour?" --csv_path data/wollongong_census.csv --index_dir artifacts/faiss_index
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Compatibility import:
# - langchain_classic hosts EnsembleRetriever in newer LangChain layout.
# - fallback kept for older versions.
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain.retrievers import EnsembleRetriever


@dataclass
class QueryResult:
    """Response bundle returned by the RAG pipeline."""

    answer: str
    sources: List[Dict]
    chart_df: pd.DataFrame


class AUCensusRAGChain:
    """Main RAG service class used by CLI, evaluation, and Streamlit UI."""

    def __init__(
        self,
        csv_path: Path = Path("data/wollongong_census.csv"),
        index_dir: Path = Path("artifacts/faiss_index"),
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        base_model: str = "meta-llama/Llama-3.2-1B-Instruct",
        adapter_path: Optional[Path] = None,
        top_k: int = 4,
        disable_llm: bool = False,
    ) -> None:
        # Store runtime configuration.
        self.csv_path = Path(csv_path)
        self.index_dir = Path(index_dir)
        self.embedding_model = embedding_model
        self.base_model = base_model
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.top_k = top_k
        self.disable_llm = disable_llm

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        # Load tabular data once and keep in memory.
        self.df = pd.read_csv(self.csv_path)
        self.suburbs = sorted(self.df["suburb"].dropna().unique().tolist())

        # Build embeddings + retrieval components.
        self.embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self.documents = self._load_or_create_documents()
        self.vectorstore = self._load_or_create_index()
        self.retriever = self._build_hybrid_retriever()

        # Generator is optional; for local CPU demos --no_llm keeps things lightweight.
        self.generator = None if self.disable_llm else self._try_load_generator()

    def _docs_path(self) -> Path:
        """JSONL cache path for converted documents."""

        return self.index_dir / "docs.jsonl"

    def _load_or_create_documents(self) -> List[Document]:
        """Load documents from cache, or generate them from CSV if missing."""

        docs_path = self._docs_path()
        if docs_path.exists():
            docs: List[Document] = []
            for line in docs_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                docs.append(Document(page_content=item["page_content"], metadata=item["metadata"]))
            if docs:
                return docs

        # Cache miss: build documents from dataframe rows.
        docs = self._build_documents_from_df(self.df)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with docs_path.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps({"page_content": doc.page_content, "metadata": doc.metadata}) + "\n")
        return docs

    @staticmethod
    def _build_documents_from_df(df: pd.DataFrame) -> List[Document]:
        """Turn each census row into a text chunk with searchable metadata.

        Why row-level documents?
        - Easy traceability in the UI (row_id, suburb, field).
        - Good enough for small prototype datasets.
        """

        docs: List[Document] = []
        for _, row in df.iterrows():
            content = (
                f"Census year: 2021\n"
                f"State: {row['state']}\n"
                f"Suburb: {row['suburb']}\n"
                f"LGA: {row['lga']}\n"
                f"Age: {int(row['age'])}\n"
                f"Age group: {row['age_group']}\n"
                f"Education level: {row['education_level']}\n"
                f"Field of study: {row['field_of_study']}\n"
                f"Employment status: {row['employment_status']}\n"
                f"Weekly income AUD: {float(row['weekly_income_aud']):.2f}\n"
                f"Annual income AUD: {float(row['annual_income_aud']):.2f}"
            )
            metadata = {
                "row_id": int(row["row_id"]),
                "suburb": row["suburb"],
                "education_level": row["education_level"],
                "field_of_study": row["field_of_study"],
                "weekly_income_aud": float(row["weekly_income_aud"]),
            }
            docs.append(Document(page_content=content, metadata=metadata))
        return docs

    def _load_or_create_index(self) -> FAISS:
        """Load persistent FAISS index if present, otherwise build and save it."""

        faiss_path = self.index_dir / "faiss"
        if faiss_path.exists():
            return FAISS.load_local(
                str(faiss_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )

        self.index_dir.mkdir(parents=True, exist_ok=True)
        vectorstore = FAISS.from_documents(self.documents, self.embeddings)
        vectorstore.save_local(str(faiss_path))
        return vectorstore

    def _build_hybrid_retriever(self) -> EnsembleRetriever:
        """Compose BM25 + dense FAISS retrievers into one weighted retriever."""

        bm25_retriever = BM25Retriever.from_documents(self.documents)
        bm25_retriever.k = self.top_k

        dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.top_k})

        # Dense gets higher weight for semantic matching, BM25 still helps exact terms.
        return EnsembleRetriever(
            retrievers=[bm25_retriever, dense_retriever],
            weights=[0.35, 0.65],
        )

    def _try_load_generator(self):
        """Attempt to load base model (+ optional LoRA adapter).

        Returns:
        - A text-generation pipeline on success.
        - None on any failure, so query() can still answer via structured logic.
        """

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

            model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)

            # If adapter exists, merge it on top of base model.
            if self.adapter_path and self.adapter_path.exists():
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(self.adapter_path))

            return pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=180,
                do_sample=False,
                temperature=0.0,
            )
        except Exception:
            return None

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize user text before keyword extraction."""

        return re.sub(r"\s+", " ", text.lower()).strip()

    def _extract_suburb(self, question: str) -> Optional[str]:
        """Best-effort suburb detector using known suburb names."""

        q = self._normalize(question)
        for suburb in self.suburbs:
            if suburb.lower() in q:
                return suburb
        if "wollongong" in q:
            return "Wollongong"
        return None

    def _extract_field(self, question: str) -> Optional[str]:
        """Map common user keywords to canonical field_of_study labels."""

        q = self._normalize(question)
        mapping = {
            "Computer Science": ["computer science", "cs", "software", "it graduate", "ict"],
            "Engineering": ["engineering", "engineer"],
            "Business": ["business", "commerce"],
            "Health": ["health", "nursing", "medical"],
            "Education": ["education", "teaching", "teacher"],
            "Arts": ["arts", "humanities"],
            "Science": ["science"],
        }
        for canonical, keys in mapping.items():
            if any(k in q for k in keys):
                return canonical
        return None

    def _extract_education(self, question: str) -> Optional[str]:
        """Map phrasing like 'graduates' or 'postgrad' to education labels."""

        q = self._normalize(question)
        if "postgrad" in q or "master" in q or "phd" in q:
            return "Postgraduate"
        if "bachelor" in q or "graduate" in q:
            return "Bachelor"
        if "diploma" in q:
            return "Diploma"
        return None

    def _structured_income_answer(self, question: str) -> Optional[str]:
        """Deterministic answer path for average income questions.

        This path is useful for:
        - CPU-only mode
        - Stable evaluation baselines
        - Guarding against LLM hallucinations on numeric questions
        """

        q = self._normalize(question)
        if "income" not in q or not any(token in q for token in ["avg", "average", "mean"]):
            return None

        suburb = self._extract_suburb(question)
        field = self._extract_field(question)
        edu = self._extract_education(question)

        filtered = self.df.copy()
        if suburb:
            filtered = filtered[filtered["suburb"].str.lower() == suburb.lower()]
        if field:
            filtered = filtered[filtered["field_of_study"].str.lower() == field.lower()]
        if edu:
            filtered = filtered[filtered["education_level"].str.lower() == edu.lower()]

        if filtered.empty:
            return "I could not find matching records in the current synthetic dataset for that income slice."

        avg_weekly = filtered["weekly_income_aud"].mean()
        avg_annual = filtered["annual_income_aud"].mean()

        filters_used = [
            suburb or "all Wollongong-region suburbs",
            field or "all fields",
            edu or "all education levels",
        ]
        return (
            f"Average weekly income is about AUD {avg_weekly:,.0f} "
            f"(annualized AUD {avg_annual:,.0f}) based on {len(filtered)} records "
            f"for {filters_used[0]}, {filters_used[1]}, {filters_used[2]}."
        )

    def _llm_answer(self, question: str, contexts: List[Document]) -> Optional[str]:
        """Generate free-form answer from retrieved contexts if LLM pipeline is available."""

        if self.generator is None:
            return None

        context_text = "\n\n".join(doc.page_content for doc in contexts)
        prompt = (
            "You are an Australian Census analyst assistant. "
            "Use only the provided context and include AUD numbers where possible.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        try:
            out = self.generator(prompt)
            text = out[0]["generated_text"]
            if "Answer:" in text:
                return text.split("Answer:", 1)[-1].strip()
            return text.strip()
        except Exception:
            return None

    def _build_chart_df(self, question: str) -> pd.DataFrame:
        """Create chart-ready data (mean weekly income by suburb).

        If a field is detected (e.g., Engineering), chart is filtered to that field.
        """

        field = self._extract_field(question)
        filtered = self.df.copy()
        if field:
            filtered = filtered[filtered["field_of_study"].str.lower() == field.lower()]

        chart_df = (
            filtered.groupby("suburb", as_index=False)["weekly_income_aud"]
            .mean()
            .rename(columns={"weekly_income_aud": "avg_weekly_income_aud"})
            .sort_values("avg_weekly_income_aud", ascending=False)
        )
        return chart_df

    def query(self, question: str) -> QueryResult:
        """Execute full query flow and return answer + sources + chart data."""

        # 1) Retrieve candidate contexts.
        contexts = self.retriever.invoke(question)
        contexts = contexts[: self.top_k]

        # 2) Try deterministic numeric answer path.
        structured = self._structured_income_answer(question)

        # 3) Optionally ask LLM for natural-language summary.
        generated = self._llm_answer(question, contexts)

        # 4) Combine outputs.
        if structured and generated:
            answer = f"{structured}\n\nModel summary: {generated}"
        elif structured:
            answer = structured
        elif generated:
            answer = generated
        else:
            answer = "Based on retrieved census records, I could not compute a confident direct answer."

        # 5) Format source snippets for UI and debugging.
        sources = []
        for doc in contexts:
            meta = dict(doc.metadata)
            meta["snippet"] = doc.page_content[:250]
            sources.append(meta)

        return QueryResult(answer=answer, sources=sources, chart_df=self._build_chart_df(question))


def parse_args() -> argparse.Namespace:
    """CLI argument parser for standalone querying."""

    parser = argparse.ArgumentParser(description="Query the AU Census RAG chain.")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--csv_path", type=Path, default=Path("data/wollongong_census.csv"))
    parser.add_argument("--index_dir", type=Path, default=Path("artifacts/faiss_index"))
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter_path", type=Path, default=Path("artifacts/lora_adapter"))
    parser.add_argument("--no_llm", action="store_true", help="Disable generator and use retrieval + structured analytics only.")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""

    args = parse_args()

    rag = AUCensusRAGChain(
        csv_path=args.csv_path,
        index_dir=args.index_dir,
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        disable_llm=args.no_llm,
    )
    result = rag.query(args.question)

    print("ANSWER")
    print(result.answer)
    print("\nSOURCES")
    for i, src in enumerate(result.sources, start=1):
        print(f"{i}. row_id={src.get('row_id')} suburb={src.get('suburb')} field={src.get('field_of_study')}")


if __name__ == "__main__":
    main()