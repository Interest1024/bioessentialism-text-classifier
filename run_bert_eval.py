import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from four_d_classifier import DIMS, load_4d_gold_jsonl

MODEL_NAME = "bert-base-uncased"
DISPLAY_MODEL_NAME = "BERT (GroupCV)"
LONG_METRICS_COLS = [
    "model",
    "dimension",
    "precision",
    "recall",
    "f1",
    "macro_4d",
]


def log_progress(msg: str, t0: float) -> None:
    """Print timestamped progress with elapsed minutes."""
    now_str = datetime.now().strftime("%H:%M:%S")
    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"[{now_str} | +{elapsed_min:.1f}m] {msg}", flush=True)


class FourDTextDataset(Dataset):
    """Tokenized dataset for multi-label 4D binary classification."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray | None,
        tokenizer,
        max_len: int = 192,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def train_and_predict_fold(
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    tokenizer,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    threshold: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Fine-tune bert-base-uncased on one fold and return binary validation predictions."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    train_ds = FourDTextDataset(train_texts, train_labels, tokenizer)
    val_ds = FourDTextDataset(val_texts, None, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(DIMS),
        problem_type="multi_label_classification",
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_list.append(probs)

    val_probs = np.vstack(probs_list) if probs_list else np.zeros((0, len(DIMS)))
    return (val_probs >= threshold).astype(int)


def compute_bert_group_cv_long_df(
    df_gold: pd.DataFrame,
    n_splits: int = 5,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
    threshold: float = 0.5,
    t0: float = 0.0,
) -> pd.DataFrame:
    """Run GroupKFold CV for BERT and return a 6-column long metrics DataFrame."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_progress(f"Using device: {device} for {MODEL_NAME}", t0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    texts = df_gold["text"].astype(str).tolist()
    y_true = df_gold[DIMS].to_numpy(dtype=int)
    groups = df_gold["doc_id"].astype(str).to_numpy()

    actual_splits = min(n_splits, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=actual_splits)
    oof_preds = np.zeros_like(y_true)

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(texts, y_true, groups), start=1):
        log_progress(
            f"Training fold {fold_idx}/{actual_splits} (train={len(train_idx)}, val={len(val_idx)})...",
            t0,
        )
        fold_preds = train_and_predict_fold(
            train_texts=[texts[i] for i in train_idx],
            train_labels=y_true[train_idx],
            val_texts=[texts[i] for i in val_idx],
            tokenizer=tokenizer,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            threshold=threshold,
            seed=42 + fold_idx,
        )
        oof_preds[val_idx] = fold_preds

    records: list[dict] = []
    f1_scores: list[float] = []
    per_dim_metrics: list[tuple[str, float, float, float]] = []

    for dim_idx, dim in enumerate(DIMS):
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true[:, dim_idx],
            oof_preds[:, dim_idx],
            average="binary",
            zero_division=0,
        )
        f1_scores.append(float(f1))
        per_dim_metrics.append((dim, float(prec), float(rec), float(f1)))

    macro_4d = round(float(np.mean(f1_scores)), 4) if f1_scores else 0.0

    for dim, prec, rec, f1 in per_dim_metrics:
        records.append({
            "model": DISPLAY_MODEL_NAME,
            "dimension": dim,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "macro_4d": macro_4d,
        })

    return pd.DataFrame(records, columns=LONG_METRICS_COLS)


def upsert_long_metrics(new_long_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Merge and overwrite rows in the 6-column long metrics CSV by (model, dimension)."""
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
    project_root = Path(__file__).resolve().parent
    annotations_dir = project_root / "data" / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)

    gold_path = annotations_dir / "4d_gold_sample_annotated_draft.jsonl"
    four_d_res_bert_path = annotations_dir / "4d_res_bert.csv"
    long_metrics_path = annotations_dir / "4d_model_metrics_long.csv"

    df_gold = load_4d_gold_jsonl(str(gold_path)).reset_index(drop=True)
    log_progress(
        f"Loaded {len(df_gold)} rows across {df_gold['doc_id'].nunique()} docs.",
        t0,
    )

    bert_long_df = compute_bert_group_cv_long_df(
        df_gold=df_gold,
        n_splits=5,
        epochs=4,
        batch_size=16,
        lr=2e-5,
        threshold=0.5,
        t0=t0,
    )

    # Save standalone BERT results to 4d_res_bert.csv and merge into the shared long table.
    bert_long_df.to_csv(four_d_res_bert_path, index=False)
    log_progress(f"Saved standalone BERT results to {four_d_res_bert_path}", t0)

    saved_df = upsert_long_metrics(bert_long_df, long_metrics_path)
    log_progress(f"Updated {long_metrics_path}", t0)

    print("\n=== BERT Evaluation Results (4d_res_bert.csv) ===")
    print(bert_long_df.to_string(index=False))
    print("\n=== Updated 4D Model Metrics (Long Format) ===")
    print(saved_df.to_string(index=False))


if __name__ == "__main__":
    main()