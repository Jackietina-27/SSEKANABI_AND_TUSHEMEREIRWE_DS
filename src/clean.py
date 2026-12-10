"""Cleaning, validity checks and scope decisions (Part A, question 3).

Reads  : data/raw/<ACCESS>_raw.csv  (+ wfp_markets_uga.csv for the merge check)
Writes : data/processed/<ACCESS>_clean.csv
         data/processed/cleaning_report.json

Deliberately offline and deterministic: no network calls, so the clean dataset
is reproducible from the raw file alone.

Every check prints a line, and every result is recorded in cleaning_report.json,
so the Part A notebook can quote the numbers instead of re-deriving them.

Run:  python src/clean.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# Geography reference data
#
# [VERIFY] Uganda's district-to-region assignment has shifted as new districts
# were created. Check this mapping against the current UBOS district list
# before it goes in the report; the sub-region column matters more than the
# region for interpretation, because Karamoja (semi-arid, chronically
# food-insecure) behaves nothing like Buganda.
# ---------------------------------------------------------------------------
SUBREGION_MAP = {
    # Central
    "Kampala": ("Central", "Kampala"),
    "Wakiso": ("Central", "Buganda"),
    "Mukono": ("Central", "Buganda"),
    "Masaka": ("Central", "Buganda"),
    "Kyankwanzi": ("Central", "Buganda"),
    # Eastern
    "Busia": ("Eastern", "Bukedi"),
    "Tororo": ("Eastern", "Bukedi"),
    "Iganga": ("Eastern", "Busoga"),
    "Jinja": ("Eastern", "Busoga"),
    "Mbale": ("Eastern", "Bugisu"),
    "Kween": ("Eastern", "Sebei"),
    "Soroti": ("Eastern", "Teso"),
    # Northern
    "Gulu": ("Northern", "Acholi"),
    "Lamwo": ("Northern", "Acholi"),
    "Lira": ("Northern", "Lango"),
    "Abim": ("Northern", "Karamoja"),
    "Amudat": ("Northern", "Karamoja"),
    "Kaabong": ("Northern", "Karamoja"),
    "Kotido": ("Northern", "Karamoja"),
    "Moroto": ("Northern", "Karamoja"),
    "Nakapiripirit": ("Northern", "Karamoja"),
    "Napak": ("Northern", "Karamoja"),
    "Adjumani": ("Northern", "West Nile"),
    "Arua": ("Northern", "West Nile"),
    "Koboko": ("Northern", "West Nile"),
    "Moyo": ("Northern", "West Nile"),
    "Yumbe": ("Northern", "West Nile"),
    # Western
    "Hoima": ("Western", "Bunyoro"),
    "Masindi": ("Western", "Bunyoro"),
    "Kiryandongo": ("Western", "Bunyoro"),
    "Isingiro": ("Western", "Ankole"),
    "Mbarara": ("Western", "Ankole"),
    "Kabale": ("Western", "Kigezi"),
    "Kabarole": ("Western", "Rwenzori"),
    "Kamwenge": ("Western", "Rwenzori"),
    "Kasese": ("Western", "Rwenzori"),
    "Kyegegwa": ("Western", "Rwenzori"),
}

MONTH_TO_SEASON = {
    m: name for name, months in config.SEASONS.items() for m in months
}


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load_raw() -> tuple[pd.DataFrame, dict]:
    """Load the raw CSV, drop the HXL tag row and coerce dtypes."""
    frame = pd.read_csv(config.RAW_CSV, low_memory=False)

    # Row 0 of an HDX file is a HXL tag row (#date, #adm1+name, ...), not an
    # observation. Left in place it forces every column to dtype object.
    hxl = frame.iloc[0].to_dict()
    frame = frame.iloc[1:].reset_index(drop=True)

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in ("price", "usdprice", "latitude", "longitude"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in ("market_id", "commodity_id"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("Int64")

    print(f"  loaded {len(frame):,} observations x {frame.shape[1]} variables")
    print(f"  dropped 1 HXL tag row: {list(hxl.values())[:4]} ...")
    return frame, {"hxl_tag_row": hxl, "rows_loaded": int(len(frame))}


# ---------------------------------------------------------------------------
# 2. Structural checks
# ---------------------------------------------------------------------------
def check_structure(frame: pd.DataFrame) -> dict:
    days = sorted(frame["date"].dt.day.dropna().unique().tolist())
    monthly = days == [15]
    currencies = frame["currency"].dropna().unique().tolist()
    priceflags = frame["priceflag"].dropna().unique().tolist()
    units = set(frame["unit"].dropna().unique())
    unexpected_units = sorted(units - config.EXPECTED_UNITS)

    # Each commodity is quoted in exactly one unit, so `unit` carries no
    # information beyond `commodity` and must not be used as a separate
    # feature - it would be perfectly collinear.
    units_per_commodity = frame.groupby("commodity")["unit"].nunique()
    multi_unit = units_per_commodity[units_per_commodity > 1].to_dict()

    print(f"  date grid          : day-of-month values {days} "
          f"-> {'strictly monthly' if monthly else 'NOT monthly'}")
    print(f"  currency           : {currencies}")
    print(f"  priceflag          : {priceflags} "
          f"({'no imputed prices' if priceflags == [config.EXPECTED_PRICEFLAG] else 'CHECK'})")
    print(f"  units              : {sorted(units)}"
          + (f"  UNEXPECTED: {unexpected_units}" if unexpected_units else ""))
    print(f"  commodities with >1 unit: {len(multi_unit)} "
          f"-> unit is nested within commodity; do NOT use unit as a feature")
    print(f"  missing values     : {int(frame.isna().sum().sum())} across all columns")

    if not monthly:
        raise ValueError("Expected a strictly monthly grid (all dates on the 15th).")

    return {
        "day_of_month_values": days,
        "strictly_monthly": bool(monthly),
        "currencies": currencies,
        "priceflags": priceflags,
        "units": sorted(units),
        "unexpected_units": unexpected_units,
        "commodities_with_multiple_units": multi_unit,
        "missing_values_total": int(frame.isna().sum().sum()),
    }


def check_duplicates(frame: pd.DataFrame) -> dict:
    key = ["date", "market_id", "commodity", "pricetype"]
    exact = int(frame.duplicated().sum())
    on_key = int(frame.duplicated(subset=key).sum())
    print(f"  exact duplicate rows        : {exact}")
    print(f"  duplicates on {tuple(key)}: {on_key}")
    if on_key:
        raise ValueError(
            "Duplicate series keys found. The lag construction in features.py "
            "requires a unique (series, month) index."
        )
    return {"exact_duplicates": exact, "duplicate_series_keys": on_key, "key": key}


def check_merge(frame: pd.DataFrame) -> dict:
    """Failed-merge check against the markets reference table (Part A q3)."""
    if not config.MARKETS_CSV.exists():
        print("  markets reference table not found - skipping merge check")
        return {"skipped": True}

    markets = pd.read_csv(config.MARKETS_CSV)
    markets["market_id"] = pd.to_numeric(markets["market_id"], errors="coerce").astype("Int64")

    unmatched = int((~frame["market_id"].isin(markets["market_id"])).sum())
    merged = frame.merge(
        markets[["market_id", "admin1", "admin2"]],
        on="market_id", how="left", suffixes=("", "_ref"),
    )
    admin1_conflicts = int((merged["admin1"] != merged["admin1_ref"]).sum())
    admin2_conflicts = int((merged["admin2"] != merged["admin2_ref"]).sum())

    print(f"  market_ids absent from the reference table : {unmatched}")
    print(f"  admin1 disagreements after the merge       : {admin1_conflicts}")
    print(f"  admin2 disagreements after the merge       : {admin2_conflicts}")
    if unmatched or admin1_conflicts or admin2_conflicts:
        print("  -> investigate before modelling; the join is NOT clean")
    else:
        print("  -> merge is clean: no orphan keys and no conflicting geography")

    return {
        "reference_rows": int(len(markets)),
        "unmatched_market_ids": unmatched,
        "admin1_conflicts": admin1_conflicts,
        "admin2_conflicts": admin2_conflicts,
    }


# ---------------------------------------------------------------------------
# 3. Validity checks on values
# ---------------------------------------------------------------------------
def check_validity(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the two-tier price rule plus coordinate and sign checks.

    Tier 1 (drop)  - impossible values: a price so far from its commodity's
                     median that it can only be a scale or entry error.
    Tier 2 (flag)  - extreme but plausible values, kept so that the Part B
                     sensitivity analysis can refit without them.
    """
    report: dict = {}

    non_positive = int((frame["price"] <= 0).sum())
    missing_price = int(frame["price"].isna().sum())
    print(f"  non-positive prices : {non_positive}")
    print(f"  missing prices      : {missing_price}")

    lat_lo, lat_hi = config.UGANDA_BBOX["lat"]
    lon_lo, lon_hi = config.UGANDA_BBOX["lon"]
    outside = int(
        (~frame["latitude"].between(lat_lo, lat_hi)
         | ~frame["longitude"].between(lon_lo, lon_hi)).sum()
    )
    print(f"  coordinates outside Uganda's bounding box: {outside}")

    # --- Tier 1: scale errors -------------------------------------------
    median = frame.groupby("commodity")["price"].transform("median")
    ratio = frame["price"] / median
    tier1 = (
        (ratio < 1 / config.TIER1_MEDIAN_RATIO)
        | (ratio > config.TIER1_MEDIAN_RATIO)
        | (frame["price"] <= 0)
        | frame["price"].isna()
    )
    dropped = frame.loc[tier1, ["date", "market", "commodity", "unit", "price"]].copy()
    dropped["commodity_median"] = median[tier1].round(0).to_numpy()
    dropped["ratio_to_median"] = ratio[tier1].round(4).to_numpy()

    print(f"\n  TIER 1 - impossible values dropped: {int(tier1.sum())}")
    if len(dropped):
        for row in dropped.itertuples(index=False):
            print(f"      {row.date.date()}  {row.market:<12} {row.commodity:<16} "
                  f"{row.price:>9,.2f} {row.unit}  median {row.commodity_median:>8,.0f}  "
                  f"ratio {row.ratio_to_median}")

    frame = frame.loc[~tier1].copy()

    # --- Tier 2: extreme but plausible ----------------------------------
    log_price = np.log(frame["price"])
    centre = frame.groupby("commodity")["price"].transform(lambda s: np.log(s).median())
    mad = frame.groupby("commodity")["price"].transform(
        lambda s: (np.log(s) - np.log(s).median()).abs().median()
    )
    robust_z = (log_price - centre) / (1.4826 * mad.replace(0, np.nan))
    frame["price_outlier_flag"] = (robust_z.abs() > config.TIER2_ROBUST_Z).fillna(False)
    frame["price_robust_z"] = robust_z.round(3)

    flagged = int(frame["price_outlier_flag"].sum())
    by_commodity = (
        frame.loc[frame["price_outlier_flag"], "commodity"].value_counts().head(6).to_dict()
    )
    print(f"\n  TIER 2 - extreme values flagged (kept): {flagged}")
    print(f"      concentrated in: {by_commodity}")
    print("      kept on purpose: Part B refits without them as a sensitivity variant")

    report.update(
        {
            "non_positive_prices": non_positive,
            "missing_prices": missing_price,
            "coordinates_outside_bbox": outside,
            "tier1_rule": f"price/commodity_median outside 1/{config.TIER1_MEDIAN_RATIO:.0f}..{config.TIER1_MEDIAN_RATIO:.0f}",
            "tier1_dropped": int(tier1.sum()),
            "tier1_rows": json.loads(
                dropped.assign(date=dropped["date"].astype(str)).to_json(orient="records")
            ),
            "tier2_rule": f"robust |z| > {config.TIER2_ROBUST_Z} on log price within commodity",
            "tier2_flagged": flagged,
            "tier2_by_commodity": by_commodity,
        }
    )
    return frame, report


# ---------------------------------------------------------------------------
# 4. Derived columns
# ---------------------------------------------------------------------------
def add_geography(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mapped = frame["admin1"].map(SUBREGION_MAP)
    unmapped = sorted(frame.loc[mapped.isna(), "admin1"].dropna().unique().tolist())

    frame["region"] = mapped.map(lambda t: t[0] if isinstance(t, tuple) else "Unknown")
    frame["subregion"] = mapped.map(lambda t: t[1] if isinstance(t, tuple) else "Unknown")

    frame["is_settlement"] = (
        frame["market"].str.contains(config.SETTLEMENT_PATTERN, case=False, na=False)
    )

    print(f"  districts mapped to region/sub-region: "
          f"{frame['admin1'].nunique() - len(unmapped)}/{frame['admin1'].nunique()}")
    if unmapped:
        print(f"  UNMAPPED districts (fix SUBREGION_MAP): {unmapped}")
    print(f"  regions    : {frame['region'].value_counts().to_dict()}")
    print(f"  sub-regions: {frame['subregion'].nunique()}")
    print(f"  refugee settlement markets: {int(frame['is_settlement'].sum()):,} rows "
          f"({100 * frame['is_settlement'].mean():.0f}%) - flagged, not dropped")

    return frame, {
        "unmapped_districts": unmapped,
        "region_counts": {k: int(v) for k, v in frame["region"].value_counts().items()},
        "subregions": int(frame["subregion"].nunique()),
        "settlement_rows": int(frame["is_settlement"].sum()),
        "settlement_share": round(float(frame["is_settlement"].mean()), 4),
    }


def add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    frame["season"] = frame["month"].map(MONTH_TO_SEASON).fillna("Unknown")
    # Continuous month index, for a linear time trend in the GLM.
    frame["t"] = (
        (frame["date"].dt.year - frame["date"].dt.year.min()) * 12
        + frame["date"].dt.month - 1
    )
    print(f"  calendar columns: year, month, season, t "
          f"(t spans 0..{int(frame['t'].max())})")
    print(f"  seasons: {frame['season'].value_counts().to_dict()}")
    return frame


def apply_scope(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop non-food items, using the publisher's own category label."""
    is_non_food = frame["category"].eq(config.NON_FOOD_CATEGORY)
    n_non_food = int(is_non_food.sum())
    commodities = sorted(frame.loc[is_non_food, "commodity"].unique().tolist())

    print(f"  category == '{config.NON_FOOD_CATEGORY}': {n_non_food:,} rows "
          f"({100 * is_non_food.mean():.0f}%) across {len(commodities)} commodities")

    if config.DROP_NON_FOOD:
        frame = frame.loc[~is_non_food].copy()
        print(f"  -> dropped (config.DROP_NON_FOOD=True); this is a FOOD price study")
        print(f"     justification: hoes, pens and jerrycans share no supply-side or")
        print(f"     seasonal mechanism with staple food prices, so pooling them would")
        print(f"     make the commodity effect meaningless to the stakeholder")
    else:
        print("  -> kept (config.DROP_NON_FOOD=False)")

    print(f"  rows remaining: {len(frame):,}")
    return frame, {
        "non_food_rows": n_non_food,
        "non_food_commodities": commodities,
        "dropped": bool(config.DROP_NON_FOOD),
        "rows_after_scope": int(len(frame)),
    }


# ---------------------------------------------------------------------------
# 5. Orchestration
# ---------------------------------------------------------------------------
def clean() -> tuple[pd.DataFrame, dict]:
    report: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": config.RAW_CSV.name,
    }

    print("\n[1] Load and parse")
    frame, rep = load_raw()
    report["load"] = rep

    print("\n[2] Structural checks")
    report["structure"] = check_structure(frame)

    print("\n[3] Duplicate checks")
    report["duplicates"] = check_duplicates(frame)

    print("\n[4] Failed-merge check against the markets reference table")
    report["merge"] = check_merge(frame)

    # Scope comes before the validity checks on purpose. The other way round,
    # the Tier 2 outlier count is inflated by non-food rows (mugs, exercise
    # books, basins) that are dropped two steps later, so the reported figure
    # would not describe the dataset actually modelled.
    print("\n[5] Scope")
    frame, rep = apply_scope(frame)
    report["scope"] = rep

    print("\n[6] Validity checks on values")
    frame, rep = check_validity(frame)
    report["validity"] = rep

    print("\n[7] Geography")
    frame, rep = add_geography(frame)
    report["geography"] = rep

    print("\n[8] Calendar")
    frame = add_calendar(frame)

    # Keep usdprice out of the clean file entirely. It is a deterministic
    # transform of the target, and the surest way to prevent it from reaching a
    # model is for it not to exist downstream.
    dropped_cols = [c for c in config.LEAKAGE_COLUMNS if c in frame.columns]
    frame = frame.drop(columns=dropped_cols)
    print(f"\n[9] Leakage prevention at source")
    print(f"  dropped from the clean dataset: {dropped_cols}")
    print("  reason: usdprice = price / exchange rate, so it reconstructs the target")
    report["leakage_columns_dropped"] = dropped_cols

    frame = frame.sort_values(["market_id", "commodity", "pricetype", "date"])
    frame = frame.reset_index(drop=True)

    report["output"] = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "date_min": str(frame["date"].min().date()),
        "date_max": str(frame["date"].max().date()),
        "commodities": int(frame["commodity"].nunique()),
        "markets": int(frame["market"].nunique()),
        "series": int(frame.groupby(config.SERIES_KEYS).ngroups),
    }
    return frame, report


def main() -> None:
    print("=" * 72)
    print("CLEANING AND VALIDITY CHECKS - Part A question 3")
    print("=" * 72)

    frame, report = clean()

    frame.to_csv(config.CLEAN_CSV, index=False, encoding="utf-8")
    report_path = config.DATA_PROCESSED / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    out = report["output"]
    print("\n" + "=" * 72)
    print("CLEAN DATASET")
    print("=" * 72)
    print(f"  rows        : {out['rows']:,}   (exam minimum 4,000)")
    print(f"  columns     : {len(out['columns'])}")
    print(f"  date range  : {out['date_min']} -> {out['date_max']}")
    print(f"  commodities : {out['commodities']}   markets: {out['markets']}")
    print(f"  series      : {out['series']}  (market x commodity x pricetype)")
    print(f"\n  saved: {config.CLEAN_CSV}")
    print(f"  report: {report_path}")

    if out["rows"] < 4000:
        raise SystemExit(
            f"FATAL: only {out['rows']} rows survived cleaning; the exam requires "
            "at least 4,000. Revisit the scope decisions in config.py."
        )
    print("  PASS: volume requirement still met after cleaning.")


if __name__ == "__main__":
    main()
