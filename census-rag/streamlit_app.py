#!/usr/bin/env python
"""Streamlit dashboard for AU Census RAG Analyzer.

This UI file is intentionally verbose and commented for study purposes.

How to run:
- python -m streamlit run streamlit_app.py

Example questions to try in chat:
- Avg income Wollongong CS grads?
- Average weekly income for Engineering Bachelor residents in Dapto?
- Average income for Health Bachelor in Fairy Meadow?
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

# Ensure local src/ can be imported when Streamlit launches from repo root.
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_chain import AUCensusRAGChain

# Basic page configuration.
st.set_page_config(page_title="AU Census RAG Analyzer", page_icon=":bar_chart:", layout="wide")
st.title("AU Census RAG Analyzer")
st.caption("Synthetic Census 2021 (Wollongong/NSW focus) with hybrid FAISS + BM25 retrieval")


@st.cache_resource(show_spinner=True)
def get_rag(
    csv_path: str,
    index_dir: str,
    base_model: str,
    adapter_path: str,
    disable_llm: bool,
):
    """Cache RAG object between Streamlit reruns.

    Why cache:
    - Building embeddings/retriever can be expensive.
    - Streamlit reruns script on every widget change.
    """

    return AUCensusRAGChain(
        csv_path=Path(csv_path),
        index_dir=Path(index_dir),
        base_model=base_model,
        adapter_path=Path(adapter_path),
        disable_llm=disable_llm,
    )


# Sidebar controls let you switch between CPU-only and model-assisted modes.
with st.sidebar:
    st.header("Settings")
    csv_path = st.text_input("CSV path", value="data/wollongong_census.csv")
    index_dir = st.text_input("FAISS index dir", value="artifacts/faiss_index")
    base_model = st.text_input("Base model", value="meta-llama/Llama-3.2-1B-Instruct")
    adapter_path = st.text_input("LoRA adapter path", value="artifacts/lora_adapter")
    disable_llm = st.toggle("CPU mode (disable generator)", value=True)

    st.markdown("---")
    st.write("Example queries:")
    st.code("Avg income Wollongong CS grads?", language="text")
    st.code("Average weekly income for Engineering Bachelor residents in Dapto?", language="text")

# Instantiate or restore cached RAG chain.
rag = get_rag(csv_path, index_dir, base_model, adapter_path, disable_llm)

# Session state keeps chat history across reruns.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Replay chat history.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Main chat input.
prompt = st.chat_input("Ask a census question...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running hybrid retrieval..."):
            result = rag.query(prompt)

        # Primary textual answer.
        st.markdown(result.answer)

        # Secondary chart: mean weekly income by suburb.
        if not result.chart_df.empty:
            fig = px.bar(
                result.chart_df,
                x="suburb",
                y="avg_weekly_income_aud",
                title="Average Weekly Income by Suburb (AUD)",
                text_auto=".0f",
            )
            fig.update_layout(xaxis_title="Suburb", yaxis_title="AUD")
            st.plotly_chart(fig, use_container_width=True)

        # Explainability panel with source rows/snippets.
        with st.expander("Sources"):
            for i, src in enumerate(result.sources, start=1):
                st.markdown(
                    f"{i}. row_id={src.get('row_id')} | suburb={src.get('suburb')} | "
                    f"field={src.get('field_of_study')} | income={src.get('weekly_income_aud')}"
                )
                st.caption(src.get("snippet", ""))

    # Save assistant response in history.
    st.session_state.messages.append({"role": "assistant", "content": result.answer})