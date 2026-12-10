"""Reproducible collection of the text corpus (Part A, question 2).

Two open APIs, neither needing a key or registration:

  1. World Bank Documents & Reports  - policy and analytical abstracts
  2. Europe PMC                      - peer-reviewed research abstracts

Both returned transient HTTP 502s during testing, so every page is fetched
with retry-and-backoff and checkpointed to disk; re-running resumes instead of
starting over.

NOT USED: the ReliefWeb API. v1 is decommissioned (HTTP 410) and v2 returns
HTTP 403 without a pre-approved `appname`.

Data minimisation (Part A, question 2 requires de-identification evidence):
  - only doc_id, source, date, title, text are retained
  - author names and affiliations are never requested or stored
  - emails, phone numbers and URLs are stripped from the retained text
  - doc_id is a source-prefixed surrogate key
  - the User-Agent carries no personal contact details

Run:  python src/collect_text.py
Out:  data/raw/<ACCESS>_text.csv, provenance.json
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from config import (
    DATA_RAW,
    EUROPEPMC_API,
    MIN_TEXT_CHARS,
    MIN_TEXT_DOCS,
    PROVENANCE_JSON,
    TEXT_CSV,
    WORLDBANK_WDS_API,
)
from http_utils import fetch_json

CHECKPOINT_DIR = DATA_RAW / "_text_checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Query terms chosen to centre the corpus on the same problem as the price
# panel: Ugandan food markets, prices, staples and food security.
WORLDBANK_QUERIES = [
    "Uganda agriculture food prices food security",
    "Uganda maize market prices smallholder",
    "Uganda agricultural markets value chain staple crops",
    "Uganda food security nutrition rural livelihoods",
]

EUROPEPMC_QUERY = (
    '(Uganda) AND ("food security" OR "food price" OR "food prices" OR maize '
    'OR sorghum OR cassava OR beans OR millet OR agriculture OR "market price" '
    'OR nutrition OR smallholder)'
)

# ---------------------------------------------------------------------------
# De-identification / cleaning of retained text
# ---------------------------------------------------------------------------
# A tag must begin with a letter after the optional "/", and may not contain
# "<". A naive r"<[^>]+>" is wrong here: in an abstract containing
# "(p < 0.001), ... <i>" it matches from the "<" of the inequality through to
# the closing ">" of the next real tag and silently deletes the clause in
# between. Measured on this corpus, the naive pattern destroyed 87 passages of
# genuine text, including effect sizes and confidence intervals.
RE_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
# Deliberately strict. A loose digit-run pattern matched 205 non-phone strings
# in this corpus - year ranges ("2009-2024") and confidence intervals
# ("0.90-0.99", "3.37-3.95") - which are exactly the quantities a food-security
# corpus needs to keep. Academic abstracts practically never carry telephone
# numbers, so this stays as a narrow safety net: an international "+" form, or
# a 3-3-4 grouped number.
RE_PHONE = re.compile(
    r"(?<![\d.])(?:\+\d[\d\s()-]{7,}\d|\d{3}[\s-]\d{3}[\s-]\d{4})(?![\d.])"
)
RE_WS = re.compile(r"\s+")


def deidentify(text: str) -> str:
    """Strip markup and any direct identifiers from a retained abstract."""
    if not isinstance(text, str):
        return ""
    # Unescape first, so "&lt;" becomes "<" and is handled by one tag rule
    # rather than surviving into the analysed text as an entity.
    text = html.unescape(text)
    text = RE_TAG.sub(" ", text)
    text = RE_URL.sub(" [URL] ", text)
    text = RE_EMAIL.sub(" [EMAIL] ", text)
    text = RE_PHONE.sub(" [PHONE] ", text)
    return RE_WS.sub(" ", text).strip()


def _cached(name: str) -> dict | None:
    path = CHECKPOINT_DIR / f"{name}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def _save_cache(name: str, payload: dict) -> None:
    (CHECKPOINT_DIR / f"{name}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Source 1: World Bank Documents & Reports
# ---------------------------------------------------------------------------
def collect_worldbank(rows_per_page: int = 100, max_pages: int = 4) -> list[dict]:
    docs: list[dict] = []
    print("\n[1/2] World Bank Documents & Reports")

    for q_index, qterm in enumerate(WORLDBANK_QUERIES):
        print(f"  query {q_index + 1}/{len(WORLDBANK_QUERIES)}: {qterm[:52]}...")
        for page in range(max_pages):
            cache_key = f"wb_q{q_index}_p{page}"
            payload = _cached(cache_key)
            if payload is None:
                payload = fetch_json(
                    WORLDBANK_WDS_API,
                    params={
                        "format": "json",
                        "qterm": qterm,
                        "rows": rows_per_page,
                        "os": page * rows_per_page,
                        # Only the fields we retain. Author fields are never requested.
                        "fl": "docna,abstracts,docdt,lang,count",
                    },
                )
                if payload is None:
                    print(f"    page {page + 1}: giving up after retries")
                    break
                _save_cache(cache_key, payload)
                time.sleep(0.5)

            documents = payload.get("documents", {})
            found = 0
            for key, value in documents.items():
                if key == "facets" or not isinstance(value, dict):
                    continue
                abstract = value.get("abstracts", {})
                if isinstance(abstract, dict):
                    abstract = abstract.get("cdata!", "")
                if not isinstance(abstract, str):
                    continue
                cleaned = deidentify(abstract)
                if len(cleaned) < MIN_TEXT_CHARS:
                    continue

                title = value.get("docna", "")
                if isinstance(title, dict):
                    # Occasionally returned as a nested structure.
                    title = " ".join(
                        str(v.get("docna", "")) for v in title.values()
                        if isinstance(v, dict)
                    )
                docs.append(
                    {
                        "doc_id": f"WB_{key}",
                        "source": "World Bank Documents & Reports",
                        "date": str(value.get("docdt", ""))[:10],
                        "title": deidentify(str(title))[:300],
                        "text": cleaned,
                    }
                )
                found += 1

            print(f"    page {page + 1}: +{found} usable")
            if len(documents) <= 1:  # only the 'facets' key left -> exhausted
                break

    print(f"  World Bank total (pre-dedup): {len(docs)}")
    return docs


# ---------------------------------------------------------------------------
# Source 2: Europe PMC
# ---------------------------------------------------------------------------
def collect_europepmc(page_size: int = 100, max_pages: int = 6) -> list[dict]:
    docs: list[dict] = []
    print("\n[2/2] Europe PMC")
    cursor = "*"

    for page in range(max_pages):
        cache_key = f"epmc_p{page}"
        payload = _cached(cache_key)
        if payload is None:
            payload = fetch_json(
                EUROPEPMC_API,
                params={
                    "query": EUROPEPMC_QUERY,
                    "format": "json",
                    "pageSize": page_size,
                    "resultType": "core",
                    "cursorMark": cursor,
                },
            )
            if payload is None:
                print(f"  page {page + 1}: giving up after retries")
                break
            _save_cache(cache_key, payload)
            time.sleep(0.6)

        results = payload.get("resultList", {}).get("result", [])
        if page == 0:
            print(f"  hitCount available: {payload.get('hitCount'):,}")

        found = 0
        for item in results:
            cleaned = deidentify(item.get("abstractText") or "")
            if len(cleaned) < MIN_TEXT_CHARS:
                continue
            docs.append(
                {
                    "doc_id": f"EPMC_{item.get('id')}",
                    "source": "Europe PMC",
                    "date": (item.get("firstPublicationDate") or "")[:10],
                    "title": deidentify(item.get("title") or "")[:300],
                    "text": cleaned,
                }
            )
            found += 1

        print(f"  page {page + 1}: +{found} usable")
        next_cursor = payload.get("nextCursorMark")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    print(f"  Europe PMC total (pre-dedup): {len(docs)}")
    return docs


def main() -> None:
    docs = collect_worldbank() + collect_europepmc()
    if not docs:
        sys.exit("FATAL: no documents collected. Check network access.")

    frame = pd.DataFrame(docs).drop_duplicates(subset="doc_id")
    # Near-duplicate guard: identical abstracts republished under two ids.
    frame = frame.drop_duplicates(subset="text")
    frame = frame[frame["text"].str.len() >= MIN_TEXT_CHARS].reset_index(drop=True)

    print("\n--- verification against the exam requirements ---")
    print(f"  documents : {len(frame):,}   (need >= {MIN_TEXT_DOCS})")
    print(f"  by source : {frame['source'].value_counts().to_dict()}")
    print(f"  text chars: median {int(frame['text'].str.len().median()):,}, "
          f"min {int(frame['text'].str.len().min()):,}")
    print(f"  columns   : {list(frame.columns)}  (no author/affiliation fields)")

    years = pd.to_datetime(frame["date"], errors="coerce").dt.year
    in_window = int(years.between(2006, 2026).sum())
    print(f"  dated within the price panel window 2006-2026: {in_window:,}")

    if len(frame) < MIN_TEXT_DOCS:
        sys.exit(
            f"FATAL: only {len(frame)} documents collected; the exam requires "
            f"at least {MIN_TEXT_DOCS}. Widen the query lists in this file."
        )
    print("  PASS: Part A question 2 text-volume requirement met.")

    frame.to_csv(TEXT_CSV, index=False, encoding="utf-8")
    print(f"\nText corpus: {TEXT_CSV}")

    provenance = {
        "text_sources": {
            "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "documents": int(len(frame)),
            "by_source": {k: int(v) for k, v in frame["source"].value_counts().items()},
            "worldbank": {
                "endpoint": WORLDBANK_WDS_API,
                "queries": WORLDBANK_QUERIES,
                "licence_note": "World Bank Documents & Reports abstracts are openly licensed; attribution required.",
            },
            "europepmc": {
                "endpoint": EUROPEPMC_API,
                "query": EUROPEPMC_QUERY,
                "licence_note": "Abstracts served by a public API intended for text mining; attribution required.",
            },
            "not_used": {
                "reliefweb": "v1 decommissioned (HTTP 410); v2 returns HTTP 403 without a pre-approved appname.",
                "gdelt": "Works without a key but is rate-limited to 1 request / 5 s and returns headlines only.",
            },
            "minimisation": [
                "Retained fields: doc_id, source, date, title, text only.",
                "Author names and affiliations never requested or stored.",
                "Emails, phone numbers and URLs stripped from retained text.",
                "doc_id is a source-prefixed surrogate key.",
                "User-Agent contains no personal contact details.",
            ],
        }
    }

    existing = {}
    if PROVENANCE_JSON.exists():
        try:
            existing = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing.update(provenance)
    PROVENANCE_JSON.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Provenance updated: {PROVENANCE_JSON.name}")


if __name__ == "__main__":
    main()
