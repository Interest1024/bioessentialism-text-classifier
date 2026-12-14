import os
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from four_d_classifier import (
    DIMS,
    classify_4d_llm,
    classical_4d_group_cv,
    eval_4d_predictions,
    load_4d_gold_jsonl,
)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
load_dotenv(PROJECT_ROOT / ".env")
client = OpenAI()

GOLD_PATH = PROJECT_ROOT / "data" / "annotations" / "4d_gold_sample_annotated_draft.jsonl"
df_gold = load_4d_gold_jsonl(str(GOLD_PATH))
print(f"Loaded gold sample: {len(df_gold)} rows | docs: {df_gold['doc_id'].nunique()}")
print(df_gold.groupby("source_type")[DIMS].sum())

# 1. Classical ML baseline (GroupKFold by doc_id)
res_tfidf = res_classical = classical_4d_group_cv(df_gold, n_splits=5)

# 2. Semantic retriever (all-MiniLM-L6-v2) for Dynamic Few-Shot
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb_matrix = embedder.encode(
    df_gold["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True
)

def get_top_k_examples(idx: int, k: int = 3) -> pd.DataFrame:
    # Exclude self when retrieving reference examples on the sample set
    sims = np.dot(emb_matrix, emb_matrix[idx])
    sims[idx] = -1.0
    top_idx = np.argsort(sims)[::-1][:k]
    return df_gold.iloc[top_idx]

# 3. Run Zero-Shot and Dynamic Few-Shot (gpt-4o-mini)
zs_rows, fs_rows = [], []
for i, row in df_gold.iterrows():
    zs_out = classify_4d_llm(client, row["text"], examples_df=None, model="gpt-4o-mini")
    fs_out = classify_4d_llm(
        client, row["text"], examples_df=get_top_k_examples(i, k=3), model="gpt-4o-mini"
    )
    zs_rows.append(zs_out)
    fs_rows.append(fs_out)

zs_pred_df = pd.DataFrame(zs_rows)
fs_pred_df = pd.DataFrame(fs_rows)

res_zs = eval_4d_predictions(df_gold, zs_pred_df, "gpt-4o-mini Zero-Shot")
res_fs = eval_4d_predictions(df_gold, fs_pred_df, "gpt-4o-mini Dynamic Few-Shot (k=3)")

comparison_table = pd.concat([res_tfidf, res_zs, res_fs], ignore_index=True)
print("\n=== 4D Evaluation Comparison ===")
print(comparison_table.to_string(index=False))

# 4. Inspect rows where Dynamic Few-Shot disagrees with gold annotations
pred_mat = fs_pred_df[DIMS].to_numpy(dtype=int)
gold_mat = df_gold[DIMS].to_numpy(dtype=int)
mismatch_mask = (pred_mat != gold_mat).any(axis=1)

disagree_df = pd.DataFrame({
    "sent_id": df_gold.loc[mismatch_mask, "sent_id"],
    "source_type": df_gold.loc[mismatch_mask, "source_type"],
    "text": df_gold.loc[mismatch_mask, "text"],
    "gold_4d": [tuple(x) for x in gold_mat[mismatch_mask]],
    "fs_pred_4d": [tuple(x) for x in pred_mat[mismatch_mask]],
    "llm_rationale": fs_pred_df.loc[mismatch_mask, "rationale"],
})
print(f"\n=== Disagreement Rows for Human Review ({len(disagree_df)} / {len(df_gold)}) ===")
print(disagree_df.to_string(index=False))

comparison_table.to_csv(PROJECT_ROOT / "data" / "annotations" / "4d_eval_metrics.csv", index=False)
disagree_df.to_csv(PROJECT_ROOT / "data" / "annotations" / "4d_eval_disagreements.csv", index=False, encoding="utf-8-sig")