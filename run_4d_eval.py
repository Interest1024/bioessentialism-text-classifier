import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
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

MAX_WORKERS = 8
LONG_METRICS_COLS = [
    "model",
    "dimension",
    "precision",
    "recall",
    "f1",
    "macro_4d",
]


def log_progress(msg: str, t0: float) -> None:
    now_str = datetime.now().strftime("%H:%M:%S")
    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"[{now_str} | +{elapsed_min:.1f}m] {msg}", flush=True)


def make_cache_key(
    mode: str,
    model: str,
    text: str,
    examples_df: pd.DataFrame | None = None,
) -> str:
    ex_payload = []
    if examples_df is not None and not examples_df.empty:
        for r in examples_df.itertuples():
            ex_payload.append({
                "text": r.text,
                "labels": {d: int(getattr(r, d)) for d in DIMS},
            })
    raw = json.dumps(
        {"mode": mode, "model": model, "text": text, "examples": ex_payload},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_llm_cache(cache_path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = rec.get("key")
            val = rec.get("result")
            if key and isinstance(val, dict):
                cache[key] = val
    return cache


def run_llm_mode_concurrent(
    client,
    df: pd.DataFrame,
    mode: str,
    model: str,
    cache: dict[str, dict],
    cache_path: Path,
    cache_lock: threading.Lock,
    t0: float,
    get_examples_fn=None,
    max_workers: int = 8,
) -> list[dict]:
    total = len(df)
    results: list[dict | None] = [None] * total
    tasks: list[tuple[int, str, str, pd.DataFrame | None]] = []
    cache_hits = 0

    for row_pos, (_, row) in enumerate(df.iterrows()):
        text = row["text"]
        ex_df = get_examples_fn(row_pos) if get_examples_fn is not None else None
        key = make_cache_key(mode=mode, model=model, text=text, examples_df=ex_df)
        with cache_lock:
            cached_val = cache.get(key)
        if cached_val is not None:
            results[row_pos] = dict(cached_val)
            cache_hits += 1
        else:
            tasks.append((row_pos, key, text, ex_df))

    log_progress(
        f"[{mode}] cache hits: {cache_hits}/{total}, pending API calls: {len(tasks)}",
        t0,
    )

    if not tasks:
        return [r if r is not None else {} for r in results]

    completed_lock = threading.Lock()
    completed_count = cache_hits

    def _worker(item: tuple[int, str, str, pd.DataFrame | None]):
        row_pos, key, text, ex_df = item
        out = classify_4d_llm(client, text, examples_df=ex_df, model=model)
        return row_pos, key, out

    with open(cache_path, "a", encoding="utf-8") as cache_file:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_worker, item) for item in tasks]
            for fut in as_completed(futures):
                row_pos, key, out = fut.result()
                results[row_pos] = out

                with cache_lock:
                    cache[key] = out
                    cache_file.write(
                        json.dumps({"key": key, "result": out}, ensure_ascii=False) + "\n"
                    )
                    cache_file.flush()

                with completed_lock:
                    completed_count += 1

    return [r if r is not None else {} for r in results]


def _normalize_to_long_metrics(df_eval: pd.DataFrame) -> pd.DataFrame:
    """Normalize evaluation results into a [model, dimension, precision, recall, f1, macro_4d] long table."""
    if df_eval.empty:
        return pd.DataFrame(columns=LONG_METRICS_COLS)

    lower_cols = {c.lower(): c for c in df_eval.columns}
    model_col = lower_cols.get("model")

    # Case A: already in long format (contains a dimension or dim column).
    dim_col = lower_cols.get("dimension") or lower_cols.get("dim")
    if dim_col is not None:
        macro_col = lower_cols.get("macro_4d") or lower_cols.get("macro_f1")
        out = pd.DataFrame({
            "model": df_eval[model_col] if model_col else "unknown",
            "dimension": df_eval[dim_col].astype(str),
            "precision": pd.to_numeric(
                df_eval[lower_cols["precision"]], errors="coerce"
            )
            if "precision" in lower_cols
            else np.nan,
            "recall": pd.to_numeric(df_eval[lower_cols["recall"]], errors="coerce")
            if "recall" in lower_cols
            else np.nan,
            "f1": pd.to_numeric(df_eval[lower_cols["f1"]], errors="coerce")
            if "f1" in lower_cols
            else np.nan,
            "macro_4d": pd.to_numeric(df_eval[macro_col], errors="coerce")
            if macro_col
            else np.nan,
        })
        if not macro_col:
            macro_map = out.groupby("model")["f1"].mean()
            out["macro_4d"] = out["model"].map(macro_map)
        for c in ("precision", "recall", "f1", "macro_4d"):
            out[c] = out[c].round(4)
        return out[LONG_METRICS_COLS]

    # Case B: wide format with dimension-prefixed/suffixed metric columns (e.g. {dim}_precision / {dim}_recall / {dim}_f1).
    records: list[dict] = []
    for _, row in df_eval.iterrows():
        m_name = str(row[model_col]) if model_col else "unknown"
        macro_val = np.nan
        for k in ("macro_4d", "MACRO_4D", "macro_f1"):
            if k in row and pd.notna(row[k]):
                macro_val = float(row[k])
                break

        dim_f1s: list[float] = []
        row_recs: list[dict] = []
        for dim in DIMS:
            p_val = row.get(f"{dim}_precision", row.get(f"precision_{dim}", np.nan))
            r_val = row.get(f"{dim}_recall", row.get(f"recall_{dim}", np.nan))
            f_val = row.get(f"{dim}_f1", row.get(f"f1_{dim}", np.nan))
            if pd.notna(f_val):
                dim_f1s.append(float(f_val))
            row_recs.append({
                "model": m_name,
                "dimension": dim,
                "precision": float(p_val) if pd.notna(p_val) else np.nan,
                "recall": float(r_val) if pd.notna(r_val) else np.nan,
                "f1": float(f_val) if pd.notna(f_val) else np.nan,
                "macro_4d": macro_val,
            })

        computed_macro = float(np.mean(dim_f1s)) if dim_f1s else np.nan
        for rec in row_recs:
            if pd.isna(rec["macro_4d"]):
                rec["macro_4d"] = computed_macro
            for c in ("precision", "recall", "f1", "macro_4d"):
                if pd.notna(rec[c]):
                    rec[c] = round(float(rec[c]), 4)
            records.append(rec)

    return pd.DataFrame(records, columns=LONG_METRICS_COLS)


def upsert_long_metrics(new_long_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Merge and overwrite rows in the long metrics CSV keyed by (model, dimension)."""
    clean_new = new_long_df[LONG_METRICS_COLS].copy()
    if out_csv.exists():
        old_df = pd.read_csv(out_csv)
        combined = pd.concat([old_df, clean_new], ignore_index=True)
        combined = combined.drop_duplicates(subset=["model", "dimension"], keep="last")
    else:
        combined = clean_new

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)
    return combined


def main() -> None:
    t0 = time.perf_counter()
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    load_dotenv(PROJECT_ROOT / ".env")
    client = OpenAI()

    annotations_dir = PROJECT_ROOT / "data" / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    GOLD_PATH = annotations_dir / "4d_gold_sample_annotated_draft.jsonl"
    CACHE_PATH = annotations_dir / "4d_llm_eval_cache.jsonl"
    LONG_METRICS_PATH = annotations_dir / "4d_model_metrics_long.csv"

    df_gold = load_4d_gold_jsonl(str(GOLD_PATH)).reset_index(drop=True)
    print(f"Loaded gold sample: {len(df_gold)} rows | docs: {df_gold['doc_id'].nunique()}")
    print(df_gold.groupby("source_type")[DIMS].sum())

    # 1. Classical ML baseline (GroupKFold by doc_id)
    log_progress("Starting classical ML GroupCV...", t0)
    res_tfidf = classical_4d_group_cv(df_gold, n_splits=5)
    log_progress("Finished classical ML GroupCV.", t0)

    # 2. Semantic retriever (all-MiniLM-L6-v2) for Dynamic Few-Shot
    log_progress("Encoding embeddings with all-MiniLM-L6-v2...", t0)
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb_matrix = embedder.encode(
        df_gold["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True
    )
    log_progress("Finished encoding embeddings.", t0)

    def get_top_k_examples(row_pos: int, k: int = 3) -> pd.DataFrame:
        sims = np.dot(emb_matrix, emb_matrix[row_pos])
        sims[row_pos] = -1.0
        top_idx = np.argsort(sims)[::-1][:k]
        return df_gold.iloc[top_idx]

    # 3. Run Zero-Shot and Dynamic Few-Shot (gpt-4o-mini) with cache & thread pool
    llm_cache = load_llm_cache(CACHE_PATH)
    cache_lock = threading.Lock()
    model_name = "gpt-4o-mini"

    log_progress(f"Starting LLM evaluation ({model_name}) on {len(df_gold)} rows...", t0)
    zs_rows = run_llm_mode_concurrent(
        client=client,
        df=df_gold,
        mode="zero_shot",
        model=model_name,
        cache=llm_cache,
        cache_path=CACHE_PATH,
        cache_lock=cache_lock,
        t0=t0,
        get_examples_fn=None,
        max_workers=MAX_WORKERS,
    )
    fs_rows = run_llm_mode_concurrent(
        client=client,
        df=df_gold,
        mode="dynamic_few_shot_k3",
        model=model_name,
        cache=llm_cache,
        cache_path=CACHE_PATH,
        cache_lock=cache_lock,
        t0=t0,
        get_examples_fn=lambda pos: get_top_k_examples(pos, k=3),
        max_workers=MAX_WORKERS,
    )
    log_progress("Finished LLM evaluation.", t0)

    zs_pred_df = pd.DataFrame(zs_rows)
    fs_pred_df = pd.DataFrame(fs_rows)

    res_zs = eval_4d_predictions(df_gold, zs_pred_df, f"{model_name} Zero-Shot")
    res_fs = eval_4d_predictions(
        df_gold, fs_pred_df, f"{model_name} Dynamic Few-Shot (k=3)"
    )

    comparison_table = pd.concat([res_tfidf, res_zs, res_fs], ignore_index=True)
    print("\n=== 4D Evaluation Comparison ===")
    print(comparison_table.to_string(index=False))

    long_metrics_df = _normalize_to_long_metrics(comparison_table)
    saved_long_df = upsert_long_metrics(long_metrics_df, LONG_METRICS_PATH)
    print("\n=== 4D Model Metrics (Long Format) ===")
    print(saved_long_df.to_string(index=False))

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

    comparison_table.to_csv(annotations_dir / "4d_eval_metrics.csv", index=False)
    disagree_df.to_csv(
        annotations_dir / "4d_eval_disagreements.csv", index=False, encoding="utf-8-sig"
    )
    log_progress("Saved long metrics, comparison metrics, and disagreements CSVs.", t0)


if __name__ == "__main__":
    main()