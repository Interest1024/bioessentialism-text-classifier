import json
import os
import re
import numpy as np
import pandas as pd

# Sentence-level inclusion filter: must explicitly reference genetic/hereditary concepts
GENETIC_SENT_RE = re.compile(
    r"\b("
    r"gene|genes|genetic|genetics|genetically|genomic|genomics|genome|genomes|"
    r"dna|chromosome\w*|allele\w*|variant\w*|mutation\w*|"
    r"heritabilit\w*|heritable|inherit\w*|polygenic|genotype\w*|epigenetic\w*"
    r")\b",
    flags=re.IGNORECASE,
)


def load_and_normalize_epmc(path: str) -> pd.DataFrame:
    """Load Europe PMC sentence CSV and normalize into unified corpus schema."""
    df = pd.read_csv(path)
    meta = df.apply(
        lambda r: json.dumps({"journal": r.get("journal")}, ensure_ascii=False),
        axis=1,
    )
    return pd.DataFrame({
        "sent_id": df["sent_id"].astype(str),
        "doc_id": df["doc_id"].astype(str),
        "source_type": df["source_type"].astype(str),
        "source_name": df["source_name"].astype(str),
        "pub_year": pd.to_numeric(df["pub_year"], errors="coerce").astype("Int64"),
        "text": df["text"].astype(str).str.strip(),
        "source_meta": meta,
    })


def load_and_normalize_guardian(path: str) -> pd.DataFrame:
    """Load Guardian sentence CSV and normalize into unified corpus schema."""
    df = pd.read_csv(path)
    meta = df.apply(
        lambda r: json.dumps(
            {
                "section": r.get("section"),
                "matched_query": r.get("matched_query"),
            },
            ensure_ascii=False,
        ),
        axis=1,
    )
    return pd.DataFrame({
        "sent_id": df["sent_id"].astype(str),
        "doc_id": df["doc_id"].astype(str),
        "source_type": df["source_type"].astype(str),
        "source_name": df["source_name"].astype(str),
        "pub_year": pd.to_numeric(df["pub_year"], errors="coerce").astype("Int64"),
        "text": df["text"].astype(str).str.strip(),
        "source_meta": meta,
    })


def clean_and_filter_corpus(epmc_df: pd.DataFrame, guardian_df: pd.DataFrame) -> pd.DataFrame:
    """Merge dual-source sentences, deduplicate, and enforce sentence-level genetic relevance."""
    combined = pd.concat([epmc_df, guardian_df], ignore_index=True)
    combined["text"] = combined["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    combined = combined[combined["text"].str.len() >= 35].copy()

    # Deduplicate on normalized text
    combined["_norm_text"] = (
        combined["text"]
        .str.lower()
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )
    combined = (
        combined.drop_duplicates(subset=["_norm_text"])
        .drop(columns=["_norm_text"])
        .reset_index(drop=True)
    )

    before_filter = len(combined)
    # Enforce strict sentence-level genetic term inclusion
    mask = combined["text"].str.contains(GENETIC_SENT_RE, na=False)
    filtered = combined[mask].reset_index(drop=True)

    filtered["char_len"] = filtered["text"].str.len()
    filtered["word_count"] = filtered["text"].str.split().str.len()

    print(f"Deduplicated combined sentences: {before_filter}")
    print(f"After strict genetic-term sentence filter: {len(filtered)} (dropped {before_filter - len(filtered)} off-topic sentences)")
    return filtered


def sample_by_doc_group(
    df: pd.DataFrame,
    target_per_source: int =150,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample sentences grouped by doc_id per source_type to prevent article leakage."""
    rng = np.random.default_rng(seed)
    sampled_parts = []

    for src_type, group_df in df.groupby("source_type", sort=True):
        doc_ids = np.array(sorted(group_df["doc_id"].unique()))
        rng.shuffle(doc_ids)

        chosen_rows = []
        for did in doc_ids:
            doc_sents = group_df[group_df["doc_id"] == did].head(3)
            for _, row in doc_sents.iterrows():
                chosen_rows.append(row)
                if len(chosen_rows) >= target_per_source:
                    break
            if len(chosen_rows) >= target_per_source:
                break

        sampled_parts.append(pd.DataFrame(chosen_rows))

    gold_df = pd.concat(sampled_parts, ignore_index=True)
    gold_df["determinism"] = ""
    gold_df["specific_aetiology"] = ""
    gold_df["naturalness"] = ""
    gold_df["homogeneity"] = ""
    gold_df["rationale"] = ""
    return gold_df


def save_gold_files(gold_df: pd.DataFrame, jsonl_path: str, csv_path: str, txt_path: str) -> None:
    """Save annotation seed as JSONL, CSV (for labeling), and TXT (for quick reading)."""
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, r in gold_df.iterrows():
            record = {
                "sent_id": r["sent_id"],
                "doc_id": r["doc_id"],
                "source_type": r["source_type"],
                "source_name": r["source_name"],
                "pub_year": None if pd.isna(r["pub_year"]) else int(r["pub_year"]),
                "text": r["text"],
                "annotations": {
                    "determinism": None,
                    "specific_aetiology": None,
                    "naturalness": None,
                    "homogeneity": None,
                },
                "rationale": "",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    gold_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with open(txt_path, "w", encoding="utf-8") as f:
        for idx, r in gold_df.iterrows():
            f.write(f"[{idx + 1:02d}] ({r['sent_id']} | {r['source_type']})\n{r['text']}\n\n")


if __name__ == "__main__":
    epmc_path = os.path.join("data", "raw", "epmc_sentences.csv")
    guardian_path = os.path.join("data", "raw", "guardian_sentences.csv")

    epmc_df = load_and_normalize_epmc(epmc_path)
    guardian_df = load_and_normalize_guardian(guardian_path)
    corpus_df = clean_and_filter_corpus(epmc_df, guardian_df)

    os.makedirs("data/processed", exist_ok=True)
    parquet_path = os.path.join("data", "processed", "corpus_sentences.parquet")
    corpus_df.to_parquet(parquet_path, index=False)

    gold_df = sample_by_doc_group(corpus_df, target_per_source=1500, seed=42)
    jsonl_path = os.path.join("data", "annotations", "gold_sample.jsonl")
    csv_path = os.path.join("data", "annotations", "4d_gold_sample_to_label.csv")
    txt_path = os.path.join("data", "annotations", "4d_gold_sample_texts.txt")
    save_gold_files(gold_df, jsonl_path=jsonl_path, csv_path=csv_path, txt_path=txt_path)

    print("\nFiltered corpus breakdown by source_type:")
    print(corpus_df["source_type"].value_counts().to_string())
    print(f"\nSaved Parquet to: {parquet_path}")
    print(f"Sampled {len(gold_df)} high-relevance gold sentences -> {csv_path} & {txt_path}")