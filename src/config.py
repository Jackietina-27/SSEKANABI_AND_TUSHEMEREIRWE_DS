

from __future__ import annotations

from pathlib import Path

ACCESS = "B40821_B38641"

PROGRAM = "MSDS1"
COURSE_UNIT = "Data Science Lifecycle"
ZIP_NAME = f"{ACCESS}_{PROGRAM}_{COURSE_UNIT}.zip"

# Reproducibility: pass this to every split, search and model.
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# Exam-mandated artefact names
RAW_CSV = DATA_RAW / f"{ACCESS}_raw.csv"
TEXT_CSV = DATA_RAW / f"{ACCESS}_text.csv"
CLEAN_CSV = DATA_PROCESSED / f"{ACCESS}_clean.csv"

STAT_MODEL_PKL = MODELS / f"{ACCESS}_Stat_model.pkl"
ML_MODEL_PKL = MODELS / f"{ACCESS}_ML_model.pkl"
RECOMMENDED_MODEL_PKL = MODELS / f"{ACCESS}_recommended_model.pkl"

# Supporting files (not submitted, but needed for reproducibility evidence)
MARKETS_CSV = DATA_RAW / "wfp_markets_uga.csv"
PROVENANCE_JSON = DATA_RAW / "provenance.json"

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
HDX_PACKAGE_API = "https://data.humdata.org/api/3/action/package_show"
HDX_PACKAGE_ID = "wfp-food-prices-for-uganda"
HDX_LICENCE = "Creative Commons Attribution for Intergovernmental Organisations (CC BY-IGO)"
HDX_ATTRIBUTION = (
    "World Food Programme Vulnerability Analysis and Mapping (WFP VAM), "
    "'Uganda - Food Prices', via the Humanitarian Data Exchange (HDX). "
    "Licensed CC BY-IGO."
)

WORLDBANK_WDS_API = "https://search.worldbank.org/api/v3/wds"
EUROPEPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Generic User-Agent: deliberately contains no personal contact details.
USER_AGENT = "dsc8203-coursework/1.0 (university coursework; python-requests)"

MIN_TEXT_DOCS = 300          # exam minimum
MIN_TEXT_CHARS = 200         # discard stubs shorter than this

# ---------------------------------------------------------------------------
# Analysis constants
# ---------------------------------------------------------------------------
# Uganda regions. [VERIFY] against the official district-to-region mapping
# before this goes in the report; district boundaries have changed over time.
REGION_MAP_NOTE = "See src/clean.py REGION_MAP; verify against UBOS district list."

# Months of the Ugandan bimodal rainfall calendar.
# [VERIFY] against a citable source before using in the report.
SEASONS = {
    "first_rains": [3, 4, 5],
    "dry_mid": [6, 7],
    "second_rains": [8, 9, 10, 11],
    "dry_main": [12, 1, 2],
}

# Hold-out design: the final 12 months are reserved as the shared test set for
# the baseline, the statistical model and every ML model and our exam requires one
# identical hold-out for fair comparison.
HOLDOUT_MONTHS = 12

# Columns that must never be used as features.
# usdprice is a deterministic transformation of price -> target leakage.
LEAKAGE_COLUMNS = ["usdprice"]

# The series identity. Observations repeat monthly within each of these groups,
# so this is both the lag key and the GroupKFold key.
SERIES_KEYS = ["market_id", "commodity", "pricetype"]

TARGET = "price"

# ---------------------------------------------------------------------------
# Scope decisions (each is reported by clean.py and is defensible either way)
# ---------------------------------------------------------------------------
# The dataset carries its own category label for non-food items: 8,671 rows
# (25%) across 22 commodities - soap, firewood, sanitary pads, charcoal,
# jerrycans, pens, hoes, pangas and so on. Use the publisher's label rather
# than a hand-maintained commodity list.
NON_FOOD_CATEGORY = "non-food"
DROP_NON_FOOD = True

# 53% of all rows come from WFP-monitored refugee settlement markets. They
# are kept: they are a different pricing regime, so clean.py flags them as
# `is_settlement` and the flag is available as a feature and as a sensitivity
# variant.
SETTLEMENT_PATTERN = "refugee settlement"

# Two-tier validity rule, tuned against the data (see clean.py):
#   Tier 1 - a price this far from its commodity's median is a scale/entry
#            error, not volatility. Catches exactly 2 rows: Maize (white) at
#            2.00 UGX/KG against a median of 1,250, and Beans at 143.82
#            against 3,200. These are dropped.
#   Tier 2 - robust |z| on log price within commodity. Extreme but plausible,
#            so they are flagged rather than dropped, and the Part B
#            sensitivity analysis refits without them.
TIER1_MEDIAN_RATIO = 20.0
TIER2_ROBUST_Z = 5.0

# Uganda bounding box, for coordinate validity checks.
UGANDA_BBOX = {"lat": (-1.6, 4.3), "lon": (29.5, 35.1)}

EXPECTED_UNITS = {"KG", "L", "Unit", "Pair", "Packet"}
EXPECTED_CURRENCY = "UGX"
EXPECTED_PRICEFLAG = "actual"
