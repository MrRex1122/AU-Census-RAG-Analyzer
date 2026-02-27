#!/usr/bin/env python
"""Hybrid RAG chain for AU Census queries.

This is a Python implementation of a LangChain4j-style retrieval workflow
for local CPU inference and optional LoRA-adapted generation.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain.retrievers import EnsembleRetriever


@dataclass
class QueryResult:
    answer: str
    sources: List[Dict]
    chart_df: pd.DataFrame


class AUCensusRAGChain:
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
        self.csv_path = Path(csv_path)
        self.index_dir = Path(index_dir)
        self.embedding_model = embedding_model
        self.base_model = base_model
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.top_k = top_k
        self.disable_llm = disable_llm

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        self.suburbs = sorted(self.df["suburb"].dropna().unique().tolist())

        self.embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self.documents = self._load_or_create_documents()
        self.vectorstore = self._load_or_create_index()
        self.retriever = self._build_hybrid_retriever()
        self.generator = None if self.disable_llm else self._try_load_generator()

    def _docs_path(self) -> Path:
        return self.index_dir / "docs.jsonl"

    def _load_or_create_documents(self) -> List[Document]:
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

        docs = self._build_documents_from_df(self.df)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with docs_path.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps({"page_content": doc.page_content, "metadata": doc.metadata}) + "\n")
        return docs

    @staticmethod
    def _build_documents_from_df(df: pd.DataFrame) -> List[Document]:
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
        bm25_retriever = BM25Retriever.from_documents(self.documents)
        bm25_retriever.k = self.top_k

        dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.top_k})

        return EnsembleRetriever(
            retrievers=[bm25_retriever, dense_retriever],
            weights=[0.35, 0.65],
        )

    def _try_load_generator(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

            model = AutoModelForCausalLM.from_pretrained(
                self.base_model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)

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
        return re.sub(r"\s+", " ", text.lower()).strip()

    def _extract_suburb(self, question: str) -> Optional[str]:
        q = self._normalize(question)
        for suburb in self.suburbs:
            if suburb.lower() in q:
                return suburb
        if "wollongong" in q:
            return "Wollongong"
        return None

    def _extract_field(self, question: str) -> Optional[str]:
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
        q = self._normalize(question)
        if "postgrad" in q or "master" in q or "phd" in q:
            return "Postgraduate"
        if "bachelor" in q or "graduate" in q:
            return "Bachelor"
        if "diploma" in q:
            return "Diploma"
        return None

    def _structured_income_answer(self, question: str) -> Optional[str]:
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
        contexts = self.retriever.invoke(question)
        contexts = contexts[: self.top_k]

        structured = self._structured_income_answer(question)
        generated = self._llm_answer(question, contexts)

        if structured and generated:
            answer = f"{structured}\n\nModel summary: {generated}"
        elif structured:
            answer = structured
        elif generated:
            answer = generated
        else:
            answer = "Based on retrieved census records, I could not compute a confident direct answer."

        sources = []
        for doc in contexts:
            meta = dict(doc.metadata)
            meta["snippet"] = doc.page_content[:250]
            sources.append(meta)

        return QueryResult(answer=answer, sources=sources, chart_df=self._build_chart_df(question))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query the AU Census RAG chain.")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--csv_path", type=Path, default=Path("data/wollongong_census.csv"))
    parser.add_argument("--index_dir", type=Path, default=Path("artifacts/faiss_index"))
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter_path", type=Path, default=Path("artifacts/lora_adapter"))
    parser.add_argument("--no_llm", action="store_true", help="Disable generator and use retrieval + structured analytics only.")
    return parser.parse_args()


def main() -> None:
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
