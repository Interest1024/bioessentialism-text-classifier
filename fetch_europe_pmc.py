import os
import re
import time
import requests
import pandas as pd
import nltk

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def fetch_europe_pmc_abstracts(query: str, max_records: int = 300) -> list[dict]:
    """Fetch literature records with abstracts via the Europe PMC REST API (no API key required)."""
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    params = {
        "query": f"({query}) AND HAS_ABSTRACT:Y",
        "resultType": "core",
        "pageSize": min(max_records, 100),
        "format": "json",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    results = resp.json().get("resultList", {}).get("result", [])

    records = []
    for item in results[:max_records]:
        abstract = item.get("abstractText", "")
        if not abstract:
            continue
        records.append({
            "doc_id": f"epmc_{item.get('pmid') or item.get('id')}",
            "source_type": "academic_abstract",
            "source_name": "Europe PMC",
            "pub_year": item.get("pubYear"),
            "journal": item.get("journalTitle"),
            "title": item.get("title", ""),
            "raw_abstract": abstract,
        })
        time.sleep(0.1)
    return records


def clean_abstract_text(text: str) -> str:
    """Remove XML/HTML tags, redundant whitespace, and trailing copyright boilerplate."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?:©|Copyright)\s*\d{4}.*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_sentences(records: list[dict], min_chars: int = 35) -> pd.DataFrame:
    """Split cleaned abstracts into a sentence-level table while preserving provenance metadata."""
    rows = []
    for rec in records:
        cleaned = clean_abstract_text(rec["raw_abstract"])
        sents = nltk.sent_tokenize(cleaned)
        for idx, sent in enumerate(sents):
            s = re.sub(r"\s+", " ", sent).strip()
            if len(s) < min_chars:
                continue
            rows.append({
                "sent_id": f"{rec['doc_id']}_s{idx:02d}",
                "doc_id": rec["doc_id"],
                "source_type": rec["source_type"],
                "source_name": rec["source_name"],
                "pub_year": rec["pub_year"],
                "journal": rec["journal"],
                "text": s,
            })

    df = pd.DataFrame(rows)
    # Deduplicate on normalized text to prevent exact duplicates from leaking across splits or retrieval
    df["_norm_text"] = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["_norm_text"]).drop(columns=["_norm_text"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    query = '("behavioral genetics" OR "polygenic score" OR "GWAS") AND ("intelligence" OR "educational attainment" OR "depression")'
    raw_docs = fetch_europe_pmc_abstracts(query=query, max_records=300)
    sent_df = split_into_sentences(raw_docs)

    os.makedirs("data/raw", exist_ok=True)
    out_path = os.path.join("data", "raw", "epmc_sentences.csv")
    sent_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Fetched abstracts: {len(raw_docs)} | Clean unique sentences: {len(sent_df)}")
    print(f"Saved to: {out_path}\n")
    print(sent_df[["sent_id", "pub_year", "text"]].head(8).to_string(index=False))