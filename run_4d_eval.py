import hashlib
import json
import os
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

def main() -> None:
    t0 = time.perf_counter()
    PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    load_dotenv(PROJECT_ROOT / ".env")
    client = OpenAI()

    annotations_dir = PROJECT_ROOT / "data" / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    GOLD_PATH = annotations_dir / "4d_gold_sample_annotated_draft.jsonl"
    CACHE_PATH = annotations_dir / "4d_llm_eval_cache.jsonl"

    df_gold = load_4d_gold_jsonl(str(GOLD_PATH)).reset_index(drop=True)
    print(f"Loaded gold sample: {len(df_gold)} rows | docs: {df_gold['doc_id'].nunique()}")
    print(df_gold.groupby("source_type")[DIMS].sum())

    # 1. Classical ML baseline (GroupKFold by doc_id)
    log_progress("Starting classical ML GroupCV...", t0)
    res_tfidf = res_classical = classical_4d_group_cv(df_gold, n_splits=5)
    log_progress("Finished classical ML GroupCV.", t0)

    # 2. Semantic retriever (all-MiniLM-L6-v2) for Dynamic Few-Shot
    log_progress("Encoding embeddings with all-MiniLM-L6-v2...", t0)
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb_matrix = embedder.encode(
        df_gold["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True
    )
    log_progress("Finished encoding embeddings.", t0)

    def get_top_k_examples(row_pos: int, k: int = 3) -> pd.DataFrame:
        # Exclude self when retrieving reference examples on the sample set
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
    log_progress("Saved metrics and disagreements CSVs. Pipeline complete.", t0)


if __name__ == "__main__":
    main()