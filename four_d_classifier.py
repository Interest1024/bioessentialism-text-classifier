import json
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
from typing import Any
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from scipy.sparse import csr_matrix

DIMS = ["determinism", "specific_aetiology", "naturalness", "homogeneity"]
DIMS_ORDER = ["determinism", "specific_aetiology", "naturalness", "homogeneity"]
DIMS_LABELS = ["determinism", "specific aetiology", "naturalness", "homogeneity"]

FOUR_D_SYSTEM_PROMPT = """You are an analytical philosophy and NLP coder operationalizing
genetic essentialism across four binary dimensions based on Reimann et al. (2025):

1. determinism (0 or 1): Claims or implies that traits, behaviors, intelligence, health, or
   outcomes are genetically determined, inevitable, fixed, or unmodifiable across normal environments.
2. specific_aetiology (0 or 1): Attributes a trait, disorder, or behavior to specific gene(s),
   genetic variant(s), mutations, or a distinct genetic/biological cause ("gene for X", specific loci/risk profile).
3. naturalness (0 or 1): Frames a genetically linked trait, origin, or ancestry as natural,
   innate/inherent essence, or normatively/biologically given rather than socially constructed.
4. homogeneity (0 or 1): Portrays individuals or groups sharing genetic markers/ancestry/traits as
   internally uniform/homogeneous or sharply bounded as a discrete category/type.

Important rules:
- Each dimension is an independent binary flag (0 or 1). Multiple dimensions can be 1 simultaneously.
- Neutral methodology, balanced gene-environment interaction statements, or environmental/nurture
  mechanisms without essentialist framing should be 0.
- For homogeneity, be conservative: only set 1 when the text clearly treats a group as uniform or
  categorically bounded by genetic essence.
- Write "rationale" FIRST, explaining the exact textual evidence, and THEN set the four 0/1 flags
  so the reasoning and binary labels are strictly consistent.

Respond ONLY with valid JSON:
{
  "rationale": "<concise explanation of textual cues and why each dimension is 0 or 1>",
  "determinism": 0,
  "specific_aetiology": 0,
  "naturalness": 0,
  "homogeneity": 0
}
"""


def load_4d_gold_jsonl(jsonl_path: str) -> pd.DataFrame:
    """Load annotated 4D JSONL dataset into a flat DataFrame with dimension columns."""
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ann = rec.get("annotations", {})
            rows.append({
                "sent_id": rec["sent_id"],
                "doc_id": rec["doc_id"],
                "source_type": rec["source_type"],
                "source_name": rec.get("source_name", ""),
                "pub_year": rec.get("pub_year"),
                "text": rec["text"],
                "determinism": int(ann.get("determinism") or 0),
                "specific_aetiology": int(ann.get("specific_aetiology") or 0),
                "naturalness": int(ann.get("naturalness") or 0),
                "homogeneity": int(ann.get("homogeneity") or 0),
                "gold_rationale": rec.get("rationale", ""),
            })
    return pd.DataFrame(rows)


def classify_4d_llm(
    client,
    text: str,
    examples_df: pd.DataFrame | None = None,
    model: str = "gpt-4o-mini",
) -> dict:
    """Classify a single sentence across 4 binary dimensions (Zero-Shot or Dynamic Few-Shot)."""
    if examples_df is not None and not examples_df.empty:
        ex_lines = []
        for r in examples_df.itertuples():
            ex_labels = {d: int(getattr(r, d)) for d in DIMS}
            ex_lines.append(
                f'- Sentence: "{r.text}"\n'
                f'  Labels: {json.dumps(ex_labels)}'
            )
        user_msg = (
            "Reference examples from the annotated corpus:\n"
            + "\n".join(ex_lines)
            + f'\n\nNow classify this target sentence:\n"{text}"'
        )
    else:
        user_msg = f'Classify this target sentence:\n"{text}"'

    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": FOUR_D_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    parsed = json.loads(resp.choices[0].message.content)
    out: dict[str, Any] = {"rationale": str(parsed.get("rationale", "")).strip()}
    for d in DIMS:
        val = parsed.get(d, 0)
        out[d] = 1 if int(val) == 1 else 0
    return out


def eval_4d_predictions(
    y_true_df: pd.DataFrame, y_pred_df: pd.DataFrame, model_name: str
) -> pd.DataFrame:
    """Compute per-dimension Precision, Recall, F1 and Macro-F1 following Reimann et al. (2025)."""
    rows = []
    f1_list = []
    for d in DIMS:
        yt = y_true_df[d].to_numpy(dtype=int)
        yp = y_pred_df[d].to_numpy(dtype=int)
        p = precision_score(yt, yp, zero_division=0)
        r = recall_score(yt, yp, zero_division=0)
        f1 = f1_score(yt, yp, zero_division=0)
        f1_list.append(f1)
        rows.append({
            "Model": model_name,
            "Dimension": d,
            "Gold_Pos": int(yt.sum()),
            "Pred_Pos": int(yp.sum()),
            "Precision": round(float(p), 3),
            "Recall": round(float(r), 3),
            "F1": round(float(f1), 3),
        })
    rows.append({
        "Model": model_name,
        "Dimension": "MACRO_4D",
        "Gold_Pos": int(y_true_df[DIMS].to_numpy().sum()),
        "Pred_Pos": int(y_pred_df[DIMS].to_numpy().sum()),
        "Precision": round(float(np.mean([x["Precision"] for x in rows])), 3),
        "Recall": round(float(np.mean([x["Recall"] for x in rows])), 3),
        "F1": round(float(np.mean(f1_list)), 3),
    })
    return pd.DataFrame(rows)


def get_classical_4d_models() -> dict:
    """Classical baselines aligned with Reimann et al. (2025) + LogReg reference."""
    return {
        "TF-IDF + MultinomialNB": MultinomialNB(),
        "TF-IDF + RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42
        ),
        "TF-IDF + LogReg": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
    }


def classical_4d_group_cv(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Evaluate MultinomialNB, RandomForest, and LogReg per dimension using GroupKFold."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=2000)
    X = vec.fit_transform(df["text"])
    y_true = df[DIMS].to_numpy(dtype=int)
    groups = df["doc_id"]
    actual_splits = min(n_splits, int(groups.nunique()))

    gkf = GroupKFold(n_splits=actual_splits)
    splits = list(gkf.split(X, y_true, groups=groups))

    all_tables = []
    for model_name, base_clf in get_classical_4d_models().items():
        y_pred = np.zeros_like(y_true)
        X_csr = csr_matrix(X) if not isinstance(X, csr_matrix) else X
        for tr_idx, va_idx in splits:
            for j in range(len(DIMS)):
                y_tr = y_true[tr_idx, j]
                if len(np.unique(y_tr)) < 2:
                    y_pred[va_idx, j] = int(y_tr[0])
                else:
                    clf = base_clf.__class__(**base_clf.get_params())
                    clf.fit(X_csr[tr_idx], y_tr)
                    y_pred[va_idx, j] = clf.predict(X_csr[va_idx])
        pred_df = pd.DataFrame(y_pred, columns=DIMS)
        all_tables.append(
            eval_4d_predictions(df, pred_df, f"{model_name} (GroupCV)")
        )
    return pd.concat(all_tables, ignore_index=True)


def bert_finetune_4d_group_cv(
    df: pd.DataFrame,
    model_name: str = "bert-base-uncased",
    n_splits: int = 5,
    epochs: int = 4,
    batch_size: int = 8,
    lr: float = 2e-5,
    max_len: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    """Fine-tune BERT per dimension under GroupKFold by doc_id."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class SentBinaryDS(Dataset):
        def __init__(self, texts, labels):
            self.enc = tokenizer(
                list(texts),
                truncation=True,
                padding=True,
                max_length=max_len,
                return_tensors="pt",
            )
            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return {
                "input_ids": self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    texts = df["text"].tolist()
    y_true = df[DIMS].to_numpy(dtype=int)
    groups = df["doc_id"]
    actual_splits = min(n_splits, int(groups.nunique()))
    gkf = GroupKFold(n_splits=actual_splits)
    splits = list(gkf.split(np.asarray(texts), y_true, groups=groups))

    y_pred = np.zeros_like(y_true)
    for tr_idx, va_idx in splits:
        tr_groups = set(groups.iloc[tr_idx])
        va_groups = set(groups.iloc[va_idx])
        assert tr_groups.isdisjoint(va_groups), "doc_id leakage detected across fold!"

        for j in range(len(DIMS)):
            y_tr = y_true[tr_idx, j]
            if len(np.unique(y_tr)) < 2:
                y_pred[va_idx, j] = int(y_tr[0])
                continue

            train_ds = SentBinaryDS([texts[i] for i in tr_idx], y_tr)
            val_ds = SentBinaryDS([texts[i] for i in va_idx], y_true[va_idx, j])
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=2
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

            model.train()
            for _ in range(epochs):
                for batch in train_loader:
                    optimizer.zero_grad()
                    outputs = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                        labels=batch["labels"].to(device),
                    )
                    outputs.loss.backward()
                    optimizer.step()

            model.eval()
            fold_preds = []
            with torch.no_grad():
                for batch in val_loader:
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
                    fold_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())

            y_pred[va_idx, j] = np.array(fold_preds, dtype=int)

    pred_df = pd.DataFrame(y_pred, columns=DIMS)
    return eval_4d_predictions(df, pred_df, f"{model_name} Fine-Tuned (GroupCV)")

def load_eval_metrics(metrics_csv_path: str | Path) -> pd.DataFrame:
    """Load 4D evaluation metrics CSV if present; return empty DataFrame otherwise."""
    path = Path(metrics_csv_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def build_4d_dot_figure(df_metrics: pd.DataFrame):
    """Build multi-panel Precision / Recall / F1 dot plot across 4D dimensions."""
    if df_metrics.empty:
        return None

    df_plot = df_metrics[df_metrics["Dimension"].isin(DIMS_ORDER)].copy()
    if df_plot.empty:
        return None

    models = list(dict.fromkeys(df_plot["Model"]))
    n_models = len(models)
    ncols = 2
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6.2 * ncols, 3.8 * nrows), squeeze=False
    )

    metric_styles = [
        ("Precision", "#6e473b", "precision"),
        ("Recall",    "#e67e22", "recall"),
        ("F1",        "#e1b12c", "f1"),
    ]

    for idx, model_name in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        sub = (
            df_plot[df_plot["Model"] == model_name]
            .set_index("Dimension")
            .reindex(DIMS_ORDER)
        )

        x = list(range(len(DIMS_ORDER)))
        for col, color, label in metric_styles:
            ax.scatter(x, sub[col], color=color, label=label, s=36, zorder=3)

        ax.set_title(model_name, fontsize=10.5, pad=10, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels(DIMS_LABELS, fontsize=8.5)
        ax.set_xlim(-0.5, len(DIMS_ORDER) - 0.5)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([round(i * 0.1, 1) for i in range(11)])
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(True, axis="both", linestyle="-", linewidth=0.6, color="#d9d9d9", zorder=0)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=3,
            frameon=False,
            fontsize=8,
            handletextpad=0.2,
            columnspacing=1.0,
        )

    for idx in range(n_models, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.45, wspace=0.2)
    return fig