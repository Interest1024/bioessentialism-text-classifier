import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from four_d_classifier import (
    DIMS,
    DIMS_ORDER,
    classify_4d_llm,
    load_4d_gold_jsonl,
)

load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="4D Genetic Essentialism Classifier",
    layout="wide",
)

ANN_DIR = PROJECT_ROOT / "data" / "annotations"
GOLD_JSONL = ANN_DIR / "4d_gold_sample_annotated_draft.jsonl"
LONG_METRICS_CSV = ANN_DIR / "4d_model_metrics_long.csv"
DISAGREE_CSV = ANN_DIR / "4d_eval_disagreements.csv"
REQUIRED_LONG_COLS = [
    "model",
    "dimension",
    "precision",
    "recall",
    "f1",
    "macro_4d",
]


@st.cache_data(show_spinner=False)
def cached_gold_df(path_str: str) -> pd.DataFrame:
    """Load the annotated gold-standard JSONL dataset with Streamlit caching."""
    return load_4d_gold_jsonl(path_str)


@st.cache_data(show_spinner=False)
def load_long_metrics_strict(csv_path: Path) -> pd.DataFrame:
    """Strictly load and validate the 6-column long-format metrics CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required metrics file: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in REQUIRED_LONG_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{csv_path.name} is missing required columns: {missing_cols}"
        )

    return pd.DataFrame({
        "Model": df["model"].astype(str),
        "Dimension": df["dimension"].astype(str),
        "Precision": pd.to_numeric(df["precision"], errors="coerce"),
        "Recall": pd.to_numeric(df["recall"], errors="coerce"),
        "F1": pd.to_numeric(df["f1"], errors="coerce"),
        "MACRO_4D": pd.to_numeric(df["macro_4d"], errors="coerce"),
    })


@st.cache_resource(show_spinner=False)
def load_retriever(texts: tuple[str, ...]):
    """Load SentenceTransformer embeddings for dynamic few-shot example retrieval."""
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embs = model.encode(
        list(texts), convert_to_numpy=True, normalize_embeddings=True
    )
    return model, embs


def get_top_k_examples(
    df: pd.DataFrame,
    embs: np.ndarray,
    embedder: SentenceTransformer,
    query: str,
    k: int = 3,
) -> pd.DataFrame:
    """Retrieve the top-k most similar annotated sentences for a query."""
    q_emb = embedder.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    )[0]
    sims = np.dot(embs, q_emb)
    top_idx = np.argsort(sims)[::-1][:k]
    return df.iloc[top_idx]


def build_single_model_dot_figure(
    model_df: pd.DataFrame, model_name: str
) -> plt.Figure:
    """Plot precision, recall, and F1 dots across the 4D dimensions for one model."""
    dims_present = [
        d for d in DIMS_ORDER if d in set(model_df["Dimension"].dropna())
    ]
    if not dims_present:
        dims_present = list(dict.fromkeys(model_df["Dimension"].dropna()))

    dim_to_row = (
        model_df.drop_duplicates(subset=["Dimension"], keep="last").set_index(
            "Dimension"
        )
    )

    x_positions = list(range(len(dims_present)))
    x_labels = [d.replace("_", " ") for d in dims_present]

    prec_vals = [
        float(dim_to_row.loc[d, "Precision"])
        if d in dim_to_row.index
        else float("nan")
        for d in dims_present
    ]
    rec_vals = [
        float(dim_to_row.loc[d, "Recall"])
        if d in dim_to_row.index
        else float("nan")
        for d in dims_present
    ]
    f1_vals = [
        float(dim_to_row.loc[d, "F1"]) if d in dim_to_row.index else float("nan")
        for d in dims_present
    ]

    fig, ax = plt.subplots(figsize=(5.6, 3.2))

    # Draw vertical guide lines so metrics for each dimension align cleanly.
    for x in x_positions:
        ax.axvline(x=x, color="#e5e7eb", linewidth=0.8, zorder=1)

    ax.scatter(
        x_positions, prec_vals, label="precision", color="#7c4d3a", s=34, zorder=3
    )
    ax.scatter(
        x_positions, rec_vals, label="recall", color="#e67e22", s=34, zorder=3
    )
    ax.scatter(
        x_positions, f1_vals, label="f1", color="#d4ac0d", s=34, zorder=3
    )

    ax.set_title(model_name, fontsize=10.5, pad=8)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylim(-0.03, 1.05)
    ax.set_yticks([i / 10 for i in range(11)])
    ax.set_yticklabels(
        ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"],
        fontsize=7.5,
    )
    ax.grid(axis="y", color="#f0f0f0", linewidth=0.7, zorder=0)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout()
    return fig


st.title("4D Genetic Essentialism Classifier")
st.caption(
    "Four-dimensional genetic essentialism evaluation and interactive tester "
    "(Determinism, Specific Aetiology, Naturalness, Homogeneity; Reimann et al., 2025)."
)

df_gold = cached_gold_df(str(GOLD_JSONL)) if GOLD_JSONL.exists() else pd.DataFrame()

tab_bench, tab_corpus, tab_live = st.tabs([
    "1. 4D Model Benchmark & Disagreements",
    "2. Dual-Source & Co-Occurrence",
    "3. Live Single-Sentence Test",
])

with tab_bench:
    try:
        df_metrics = load_long_metrics_strict(LONG_METRICS_CSV)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.info(
            "Run `run_4d_eval.py` first to generate `data/annotations/4d_model_metrics_long.csv`."
        )
        df_metrics = pd.DataFrame()

    if not df_metrics.empty:
        dim_filter = [
            d for d in DIMS_ORDER if d in set(df_metrics["Dimension"].dropna())
        ]
        if not dim_filter:
            dim_filter = list(dict.fromkeys(df_metrics["Dimension"].dropna()))

        available_models = list(
            dict.fromkeys(
                df_metrics[df_metrics["Dimension"].isin(dim_filter)]["Model"].dropna()
            )
        )

        selected_models = st.multiselect(
            "Select models to display",
            options=available_models,
            default=available_models,
            key="bench_selected_models",
        )

        filtered_metrics = df_metrics[
            df_metrics["Model"].isin(selected_models)
        ].copy()

        st.subheader("Model MACRO_4D Summary")
        summary_df = (
            filtered_metrics[["Model", "MACRO_4D"]]
            .drop_duplicates(subset=["Model"])
            .sort_values("MACRO_4D", ascending=False)
            .reset_index(drop=True)
        )
        st.dataframe(summary_df, use_container_width=True)

        st.subheader("Per-Dimension Metrics (Long Table)")
        st.dataframe(filtered_metrics, use_container_width=True)

        st.subheader("Per-Model Dot Plots Across 4D Dimensions")
        plottable_models = [
            m_name
            for m_name in selected_models
            if not filtered_metrics[filtered_metrics["Model"] == m_name].empty
        ]
        # Render two model dot plots per row to keep figures compact and scannable.
        for i in range(0, len(plottable_models), 2):
            cols = st.columns(2)
            for col, model_name in zip(cols, plottable_models[i : i + 2]):
                model_sub = filtered_metrics[
                    filtered_metrics["Model"] == model_name
                ]
                fig = build_single_model_dot_figure(model_sub, model_name)
                with col:
                    st.pyplot(fig, clear_figure=True, use_container_width=True)
                plt.close(fig)

    if DISAGREE_CSV.exists():
        st.subheader("Disagreement Rows for Human Review")
        st.dataframe(pd.read_csv(DISAGREE_CSV), use_container_width=True)

with tab_corpus:
    if not df_gold.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Positive Labels by Source Type")
            st.dataframe(
                df_gold.groupby("source_type")[DIMS].sum(),
                use_container_width=True,
            )
        with c2:
            st.subheader("4D Co-Occurrence Matrix")
            st.dataframe(
                df_gold[DIMS].T.dot(df_gold[DIMS]), use_container_width=True
            )
    else:
        st.info("`4d_gold_sample_annotated_draft.jsonl` not found.")

with tab_live:
    st.subheader("Single-Sentence 4D Classification")
    col_in, col_opt = st.columns([3, 1])
    with col_in:
        text_input = st.text_area(
            "Sentence to classify",
            value="Researchers found a genetic variant linked to differences in body weight.",
            height=96,
        )
    with col_opt:
        mode = st.radio(
            "Prompting Mode",
            ["Zero-Shot", "Dynamic Few-Shot (k=3)"],
            index=0,
        )
        model_name = st.selectbox("Model", ["gpt-4o-mini"], index=0)

    # Only run model inference when the user explicitly clicks the button.
    if st.button("Classify 4D", type="primary"):
        if not text_input.strip():
            st.warning("Please enter a sentence first.")
        else:
            client = OpenAI()
            examples = None
            if mode.startswith("Dynamic"):
                if df_gold.empty:
                    st.warning(
                        "Gold dataset not found; falling back to Zero-Shot without retrieved examples."
                    )
                else:
                    with st.spinner("Retrieving few-shot examples..."):
                        embedder, embs = load_retriever(
                            tuple(df_gold["text"].tolist())
                        )
                        examples = get_top_k_examples(
                            df_gold, embs, embedder, text_input.strip(), k=3
                        )

            with st.spinner("Classifying sentence..."):
                result = classify_4d_llm(
                    client,
                    text_input.strip(),
                    examples_df=examples,
                    model=model_name,
                )

            metric_cols = st.columns(len(DIMS))
            for col, dim in zip(metric_cols, DIMS):
                col.metric(dim, int(result[dim]))

            st.markdown("**Rationale (Reason-First):**")
            st.write(result.get("rationale", ""))

            if examples is not None:
                with st.expander("Retrieved Few-Shot Examples"):
                    st.dataframe(
                        examples[["sent_id", "source_type", "text"] + DIMS],
                        use_container_width=True,
                    )