import argparse
import json
import os
import pandas as pd


def to_binary_or_none(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes"}:
        return 1
    if s in {"0", "0.0", "false", "no"}:
        return 0
    raise ValueError(f"Unexpected annotation value: {val}")


def sync_csv_to_jsonl(csv_path: str, jsonl_path: str) -> None:
    df = pd.read_csv(csv_path)
    os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            pub_year = None
            if "pub_year" in df.columns and not pd.isna(r.get("pub_year")):
                try:
                    pub_year = int(r["pub_year"])
                except (ValueError, TypeError):
                    pub_year = r["pub_year"]

            record = {
                "sent_id": str(r["sent_id"]),
                "doc_id": str(r["doc_id"]) if "doc_id" in df.columns and pd.notna(r.get("doc_id")) else None,
                "source_type": str(r["source_type"]) if "source_type" in df.columns and pd.notna(r.get("source_type")) else None,
                "source_name": str(r["source_name"]) if "source_name" in df.columns and pd.notna(r.get("source_name")) else None,
                "pub_year": pub_year,
                "text": str(r["text"]),
                "annotations": {
                    "determinism": to_binary_or_none(r.get("determinism")),
                    "specific_aetiology": to_binary_or_none(r.get("specific_aetiology")),
                    "naturalness": to_binary_or_none(r.get("naturalness")),
                    "homogeneity": to_binary_or_none(r.get("homogeneity")),
                },
                "rationale": "" if pd.isna(r.get("rationale")) else str(r.get("rationale")),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Synced {len(df)} records from {csv_path} -> {jsonl_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert annotated 4D CSV into JSONL.")
    parser.add_argument(
        "--csv",
        default="data/annotations/4d_gold_sample_annotated_draft.csv",
        help="Input annotated CSV path",
    )
    parser.add_argument(
        "--jsonl",
        default="data/annotations/4d_gold_sample_annotated_draft.jsonl",
        help="Output JSONL path",
    )
    args = parser.parse_args()
    sync_csv_to_jsonl(args.csv, args.jsonl)