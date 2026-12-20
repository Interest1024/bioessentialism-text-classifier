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

def fetch_europe_pmc_abstracts(
    query: str,
    max_records: int = 500,
    page_size: int = 200,
    sleep_sec: float = 0.2,
    max_retries: int = 5,
) -> list[dict]:
    """Fetch literature records with abstracts via Europe PMC REST API with retry & cursor pagination."""
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    cursor_mark = "*"
    records: list[dict] = []
    seen_ids: set[str] = set()
    retry_statuses = {429, 500, 502, 503, 504}

    while len(records) < max_records:
        batch_size = min(page_size, 1000, max_records - len(records))
        params = {
            "query": f"({query}) AND HAS_ABSTRACT:Y",
            "resultType": "core",
            "pageSize": batch_size,
            "cursorMark": cursor_mark,
            "format": "json",
        }

        data = None
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, params=params, timeout=30)
                if resp.status_code in retry_statuses:
                    raise requests.HTTPError(f"{resp.status_code} Server Error", response=resp)
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as exc:
                if attempt == max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"Europe PMC request failed ({exc}), retrying in {wait}s ({attempt + 1}/{max_retries})...")
                time.sleep(wait)

        if not data:
            break

        results = data.get("resultList", {}).get("result", [])
        if not results:
            break

        for item in results:
            abstract = item.get("abstractText", "")
            if not abstract:
                continue
            raw_id = str(item.get("pmid") or item.get("id") or "")
            doc_id = f"epmc_{raw_id}"
            if raw_id and doc_id in seen_ids:
                continue
            if raw_id:
                seen_ids.add(doc_id)

            records.append({
                "doc_id": doc_id,
                "source_type": "academic_abstract",
                "source_name": "Europe PMC",
                "pub_year": item.get("pubYear"),
                "journal": item.get("journalTitle"),
                "title": item.get("title", ""),
                "raw_abstract": abstract,
            })
            if len(records) >= max_records:
                break

        next_cursor = data.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor_mark:
            break
        cursor_mark = next_cursor
        time.sleep(sleep_sec)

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

    if not rows:
        return pd.DataFrame(
            columns=["sent_id", "doc_id", "source_type", "source_name", "pub_year", "journal", "text"]
        )

    df = pd.DataFrame(rows)
    df["_norm_text"] = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["_norm_text"]).drop(columns=["_norm_text"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    query = (
        '("behavioral genetics" OR "behavioural genetics" OR "polygenic score" OR "GWAS") '
        'AND ("intelligence" OR "educational attainment" OR "depression" OR "personality" OR "behavior" OR "behaviour")'
    )
    raw_docs = fetch_europe_pmc_abstracts(query=query, max_records=500, page_size=200)
    sent_df = split_into_sentences(raw_docs)

    os.makedirs("data/raw", exist_ok=True)
    out_path = os.path.join("data", "raw", "epmc_sentences.csv")
    sent_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Fetched abstracts: {len(raw_docs)} | Clean unique sentences: {len(sent_df)}")
    print(f"Saved to: {out_path}\n")
    print(sent_df[["sent_id", "pub_year", "text"]].head(8).to_string(index=False))