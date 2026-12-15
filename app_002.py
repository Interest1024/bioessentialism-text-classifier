import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path
from four_d_classifier import DIMS_ORDER, build_4d_dot_figure, load_eval_metrics
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from four_d_classifier import DIMS, classify_4d_llm, load_4d_gold_jsonl

load_dotenv(PROJECT_ROOT / ".env")
st.set_page_config(
    page_title="4D Genetic Essentialism Classifier",
    layout="wide",
)

ANN_DIR = PROJECT_ROOT / "data" / "annotations"
GOLD_JSONL = ANN_DIR / "4d_gold_sample_annotated_draft.jsonl"
METRICS_CSV = ANN_DIR / "4d_eval_metrics.csv"
DISAGREE_CSV = ANN_DIR / "4d_eval_disagreements.csv"


@st.cache_data
def cached_gold_df(path_str: str) -> pd.DataFrame:
    return load_4d_gold_jsonl(path_str)


@st.cache_resource
def load_retriever(texts: tuple[str, ...]):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embs = model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
    return model, embs


def get_top_k_examples(df: pd.DataFrame, embs: np.ndarray, embedder, query: str, k: int = 3) -> pd.DataFrame:
    q_emb = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = np.dot(embs, q_emb)
    top_idx = np.argsort(sims)[::-1][:k]
    return df.iloc[top_idx]


@st.cache_data(show_spinner=False)
def get_cached_metrics(csv_path: str):
    return load_eval_metrics(csv_path)

st.title("4D Genetic Essentialism Classifier")
st.caption(
    "Four-dimensional binary framework aligned with Reimann et al. (2025): "
    "Determinism, Specific Aetiology, Naturalness, and Homogeneity."
)

df_gold = cached_gold_df(str(GOLD_JSONL)) if GOLD_JSONL.exists() else pd.DataFrame()

tab_classify, tab_bench, tab_corpus = st.tabs([
    "1. 4D Sentence Analyzer",
    "2. 4D Model Benchmark & Disagreements",
    "3. Dual-Source & Co-Occurrence",
])

with tab_classify:
    col_in, col_opt = st.columns([3, 1])
    with col_in:
        text_input = st.text_area(
            "Sentence to classify",
            value="Researchers found a genetic variant linked to differences in body weight.",
            height=96,
        )
    with col_opt:
        mode = st.radio("Prompting Mode", ["Zero-Shot", "Dynamic Few-Shot (k=3)"], index=0)
        model_name = st.selectbox("Model", ["gpt-4o-mini"], index=0)

    if st.button("Classify 4D", type="primary"):
        if not text_input.strip():
            st.warning("Please enter a sentence first.")
        else:
            from openai import OpenAI

            client = OpenAI()
            examples = None
            if mode.startswith("Dynamic") and not df_gold.empty:
                embedder, embs = load_retriever(tuple(df_gold["text"].tolist()))
                examples = get_top_k_examples(df_gold, embs, embedder, text_input, k=3)

            result = classify_4d_llm(client, text_input.strip(), examples_df=examples, model=model_name)
            metric_cols = st.columns(len(DIMS))
            for col, dim in zip(metric_cols, DIMS):
                col.metric(dim, int(result[dim]))

            st.markdown("**Rationale (Reason-First):**")
            st.write(result["rationale"])

            if examples is not None:
                with st.expander("Retrieved Few-Shot Examples"):
                    st.dataframe(examples[["sent_id", "source_type", "text"] + DIMS], use_container_width=True)

with tab_bench:
    if METRICS_CSV.exists():
        df_metrics = load_eval_metrics(METRICS_CSV)

        st.subheader("Model Comparison Across 4 Dimensions")
        st.dataframe(df_metrics, use_container_width=True)

        st.subheader("Model Performance Across 4D Dimensions")
        available_models = list(
            dict.fromkeys(
                df_metrics[df_metrics["Dimension"].isin(DIMS_ORDER)]["Model"]
            )
        )
        selected_models = st.multiselect(
            "Select models to display",
            options=available_models,
            default=available_models,
            key="bench_selected_models",
        )

        filtered_metrics = df_metrics[df_metrics["Model"].isin(selected_models)]
        fig = build_4d_dot_figure(filtered_metrics)
        if fig is not None:
            st.pyplot(fig, clear_figure=True, use_container_width=True)
            plt.close(fig)
    else:
        st.info(
            "No evaluation metrics CSV found yet. Run `run_4d_eval.py` or "
            "`03_4d_reimann_comparison.ipynb` to generate `4d_eval_metrics.csv`."
        )

    if DISAGREE_CSV.exists():
        st.subheader("Disagreement Rows for Review")
        st.dataframe(pd.read_csv(DISAGREE_CSV), use_container_width=True)
    
with tab_corpus:
    if not df_gold.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Positive Labels by Source Type")
            st.dataframe(df_gold.groupby("source_type")[DIMS].sum(), use_container_width=True)
        with c2:
            st.subheader("4D Co-Occurrence Matrix")
            st.dataframe(df_gold[DIMS].T.dot(df_gold[DIMS]), use_container_width=True)
    else:
        st.info("`4d_gold_sample_annotated_draft.jsonl` not found.")