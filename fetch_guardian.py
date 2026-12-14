import os
import re
import time
import requests
import pandas as pd
import nltk
from dotenv import load_dotenv

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

GENETIC_DOC_RE = re.compile(
    r"\b(gene|genes|genetic|genetics|genomic|genomics|dna|heritabilit\w*|inherit\w*|polygenic)\b",
    flags=re.IGNORECASE,
)


def fetch_guardian_articles(
    api_key: str,
    queries: list[str],
    section: str = "science",
    from_date: str = "2018-01-01",
    page_size: int = 40,
    min_genetic_mentions: int = 2,
) -> list[dict]:
    """Fetch science articles from The Guardian API with strict genetic relevance filtering."""
    endpoint = "https://content.guardianapis.com/search"
    seen_ids = set()
    records = []

    for q in queries:
        params = {
            "api-key": api_key,
            "q": q,
            "section": section,
            "from-date": from_date,
            "page-size": page_size,
            "show-fields": "headline,standfirst,bodyText,byline",
        }
        resp = requests.get(endpoint, params=params, timeout=30)
        resp.raise_for_status()
        results = resp.json().get("response", {}).get("results", [])

        for item in results:
            art_id = item.get("id")
            if not art_id or art_id in seen_ids:
                continue
            fields = item.get("fields", {})
            body_text = fields.get("bodyText", "")
            if not body_text:
                continue

            # Exclude incidental mentions (e.g., animal tool-use stories mentioning genetics once)
            if len(GENETIC_DOC_RE.findall(body_text)) < min_genetic_mentions:
                continue

            seen_ids.add(art_id)
            records.append({
                "doc_id": f"guardian_{art_id.replace('/', '_')}",
                "source_type": "media_article",
                "source_name": "The Guardian",
                "pub_year": (item.get("webPublicationDate") or "")[:4],
                "section": item.get("sectionName"),
                "matched_query": q,
                "title": fields.get("headline") or item.get("webTitle", ""),
                "raw_text": body_text,
            })
            time.sleep(0.1)

    return records


def clean_guardian_text(text: str) -> str:
    """Normalize whitespace and strip common Guardian newsletter/promo tail boilerplate."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(
        r"(Sign up to .*?newsletter.*|Explore more on these topics.*)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_guardian_sentences(records: list[dict], min_chars: int = 35) -> pd.DataFrame:
    """Split cleaned Guardian articles into sentence-level rows with provenance metadata."""
    rows = []
    for rec in records:
        cleaned = clean_guardian_text(rec["raw_text"])
        sents = nltk.sent_tokenize(cleaned)
        for idx, sent in enumerate(sents):
            s = re.sub(r"\s+", " ", sent).strip()
            if len(s) < min_chars:
                continue
            rows.append({
                "sent_id": f"{rec['doc_id']}_s{idx:03d}",
                "doc_id": rec["doc_id"],
                "source_type": rec["source_type"],
                "source_name": rec["source_name"],
                "pub_year": rec["pub_year"],
                "section": rec["section"],
                "matched_query": rec["matched_query"],
                "text": s,
            })

    if not rows:
        return pd.DataFrame(columns=[
            "sent_id", "doc_id", "source_type", "source_name",
            "pub_year", "section", "matched_query", "text"
        ])

    df = pd.DataFrame(rows)
    df["_norm_text"] = df["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["_norm_text"]).drop(columns=["_norm_text"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    load_dotenv()
    api_key = (os.environ.get("GUARDIAN_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Please set GUARDIAN_API_KEY in your .env file or environment before running.")

    # Require explicit pairing of genetic terms with behavioral/trait terms
    queries = [
        "(genetics OR genes OR DNA) AND intelligence",
        "(genetics OR genes OR DNA) AND depression",
        "(genetics OR genes OR DNA) AND behavior",
        "(genetics OR genes OR DNA) AND personality",
    ]
    raw_articles = fetch_guardian_articles(
        api_key=api_key,
        queries=queries,
        section="science",
        from_date="2018-01-01",
        page_size=40,
        min_genetic_mentions=2,
    )
    print(f"Fetched relevant articles: {len(raw_articles)}")
    sent_df = split_guardian_sentences(raw_articles)

    os.makedirs("data/raw", exist_ok=True)
    out_path = os.path.join("data", "raw", "guardian_sentences.csv")
    sent_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"Clean unique raw sentences: {len(sent_df)} | Saved to: {out_path}")