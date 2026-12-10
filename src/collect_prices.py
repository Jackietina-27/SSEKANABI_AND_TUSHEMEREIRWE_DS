"""Reproducible collection of the structured dataset (Part A, question 2).

Source : WFP Vulnerability Analysis and Mapping, "Uganda - Food Prices"
Access : Humanitarian Data Exchange (HDX) CKAN API -> signed S3 download
Licence: CC BY-IGO (attribution required; recorded in provenance.json)

The resource URL is resolved through the CKAN API rather than hard-coded, so
the script keeps working when HDX re-publishes the file under a new resource id.

Run:  python src/collect_prices.py
Out:  data/raw/<ACCESS>_raw.csv, data/raw/wfp_markets_uga.csv, provenance.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from config import (
    HDX_ATTRIBUTION,
    HDX_LICENCE,
    HDX_PACKAGE_API,
    HDX_PACKAGE_ID,
    MARKETS_CSV,
    PROVENANCE_JSON,
    RAW_CSV,
)
from http_utils import fetch_bytes, fetch_json


def resolve_resources() -> dict[str, dict]:
    """Return {resource_name: resource_dict} for the HDX package."""
    print(f"Resolving HDX package '{HDX_PACKAGE_ID}' ...")
    payload = fetch_json(HDX_PACKAGE_API, params={"id": HDX_PACKAGE_ID})
    if payload is None or not payload.get("success"):
        sys.exit("FATAL: could not reach the HDX package API.")

    result = payload["result"]
    print(f"  package     : {result.get('title')}")
    print(f"  licence     : {result.get('license_title')}")
    print(f"  last updated: {result.get('metadata_modified')}")

    resources = {}
    for res in result.get("resources", []):
        if str(res.get("format", "")).upper() == "CSV":
            resources[res["name"]] = res
    if not resources:
        sys.exit("FATAL: no CSV resources found in the HDX package.")

    for name, res in resources.items():
        print(f"  resource    : {name}  ({res.get('size')} bytes)")
    return resources


def download(res: dict, destination) -> bytes:
    """Download one CSV resource to `destination`, following redirects."""
    print(f"Downloading '{res['name']}' ...")
    content = fetch_bytes(res["url"])
    if content is None:
        sys.exit(f"FATAL: download failed for {res['name']}.")

    # Guard against the silent-redirect failure: an HTML stub instead of data.
    head = content[:200].lstrip().lower()
    if head.startswith(b"<!doctype") or head.startswith(b"<html"):
        sys.exit(
            "FATAL: the server returned HTML, not CSV. The redirect to the "
            "signed download URL was not followed."
        )

    destination.write_bytes(content)
    print(f"  wrote {destination.name}  ({len(content):,} bytes)")
    return content


def main() -> None:
    resources = resolve_resources()

    prices_res = next(
        (r for n, r in resources.items() if "price" in n.lower()), None
    )
    markets_res = next(
        (r for n, r in resources.items() if "market" in n.lower()), None
    )
    if prices_res is None:
        sys.exit("FATAL: could not identify the food-prices resource.")

    prices_bytes = download(prices_res, RAW_CSV)
    if markets_res is not None:
        download(markets_res, MARKETS_CSV)

    # ---- verify the download against the exam's Part A thresholds ----------
    # Row 0 of the HDX file is a HXL tag row, not an observation.
    frame = pd.read_csv(RAW_CSV, low_memory=False)
    hxl_row = frame.iloc[0].to_dict()
    data_rows = len(frame) - 1

    print("\n--- verification against the exam requirements ---")
    print(f"  observations (excluding HXL row): {data_rows:,}   (need >= 4,000)")
    print(f"  variables                       : {frame.shape[1]}        (need >= 8)")
    print(f"  columns                         : {list(frame.columns)}")

    if data_rows < 4000:
        sys.exit("FATAL: fewer than 4,000 observations downloaded.")
    if frame.shape[1] < 8:
        sys.exit("FATAL: fewer than 8 variables downloaded.")

    dated = pd.to_datetime(frame.iloc[1:]["date"], errors="coerce")
    print(f"  date range                      : {dated.min().date()} -> {dated.max().date()}")
    print("  PASS: Part A question 2 volume requirements met.")

    # ---- provenance record (README must cite source + collection date) ----
    provenance = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "structured_source": {
            "publisher": "WFP Vulnerability Analysis and Mapping (VAM)",
            "dataset": prices_res["name"],
            "access_route": "HDX CKAN API -> signed S3 download",
            "package_api": f"{HDX_PACKAGE_API}?id={HDX_PACKAGE_ID}",
            "resource_url": prices_res["url"],
            "licence": HDX_LICENCE,
            "attribution": HDX_ATTRIBUTION,
            "bytes": len(prices_bytes),
            "sha256": hashlib.sha256(prices_bytes).hexdigest(),
            "observations_excluding_hxl_row": int(data_rows),
            "variables": int(frame.shape[1]),
            "date_min": str(dated.min().date()),
            "date_max": str(dated.max().date()),
            "hxl_tag_row": hxl_row,
            "notes": [
                "Row 0 is a HXL tag row, not an observation; drop it in clean.py.",
                "usdprice is a deterministic transform of price -> target leakage; never use as a feature.",
                "commodity includes non-food items (e.g. Charcoal).",
                "Multiple incompatible units (KG, L, Unit, Pair, Packet).",
                "Prices are nominal UGX across ~20 years; deflate before cross-year comparison.",
            ],
        },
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
    print(f"\nProvenance written to {PROVENANCE_JSON.name}")
    print(f"Raw dataset: {RAW_CSV}")


if __name__ == "__main__":
    main()
