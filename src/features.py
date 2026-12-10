"""Leakage-safe, group-aware feature construction (Part A q3, Part B q3).

The rule enforced here: the target is `price` in month t, and no feature may
use information from month t or later. Every price-derived feature is lagged
by at least one calendar month, and `audit_leakage()` checks this before any
model is fitted.

The lags are calendar-aware rather than `groupby().shift(1)`. Only 84% of
consecutive observations within a series are one month apart; 4,503 steps are
three-month gaps, because collection moved between monthly and quarterly in
places. A plain `shift(1)` returns "the previous observation", mixing 1-month
and 3-month lags in one column, which corrupts the feature and understates the
forecasting horizon.

So each series is indexed by calendar month and months t-1, t-2, t-3 and t-12
are looked up explicitly. A lag is NaN when that month was not observed, and
`lag_gap_months` records how stale the most recent observation is.

Run directly to build and report the feature frame:
    python src/features.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

TARGET = config.TARGET
SERIES_KEYS = config.SERIES_KEYS

LAGS = (1, 2, 3, 12)
ROLL_WINDOW = 3

# The canonical modelling sample.
#
# The exam requires "the same final hold-out test set for all models to
# ensure a fair comparison", which only holds if the sample is fixed once,
# before any model is chosen. These are the columns the Gamma GLM needs, so
# requiring them here means the statistical model and every ML model see
# identical rows and an identical hold-out. The remaining lags (2, 3, 12) stay
# nullable and are imputed inside the Pipeline, which the GLM does not use.
#
# Do not vary this per model: dropping rows inside one model's script is how
# the comparison stops being fair.
MODEL_REQUIRED: tuple[str, ...] = ("price_lag1", f"price_roll{ROLL_WINDOW}")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_clean() -> pd.DataFrame:
    frame = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    frame["date"] = pd.to_datetime(frame["date"])
    for col in config.LEAKAGE_COLUMNS:
        if col in frame.columns:
            raise ValueError(
                f"'{col}' is present in the clean dataset but is banned as a "
                "feature (deterministic transform of the target). Re-run clean.py."
            )
    return frame


def add_series_id(frame: pd.DataFrame) -> pd.DataFrame:
    """One identifier per repeated entity: the GroupKFold and lag key."""
    frame = frame.copy()
    frame["series_id"] = (
        frame[SERIES_KEYS].astype(str).agg("|".join, axis=1)
    )
    frame["period"] = frame["date"].dt.to_period("M")
    return frame


# ---------------------------------------------------------------------------
# Calendar-aware lags
# ---------------------------------------------------------------------------
def add_calendar_lags(frame: pd.DataFrame, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """Add price_lag{L} for each L, aligned on exact calendar months."""
    frame = frame.sort_values(["series_id", "period"]).copy()

    lookup = frame.set_index(["series_id", "period"])[TARGET]
    if not lookup.index.is_unique:
        raise ValueError(
            "(series_id, period) is not unique. clean.py should have caught "
            "duplicate series keys."
        )

    for lag in lags:
        index = pd.MultiIndex.from_arrays(
            [frame["series_id"], frame["period"] - lag],
            names=["series_id", "period"],
        )
        frame[f"price_lag{lag}"] = lookup.reindex(index).to_numpy()

    # Strictly backward-looking rolling mean: the mean of months t-1..t-3.
    roll_cols = [f"price_lag{l}" for l in (1, 2, 3) if f"price_lag{l}" in frame]
    frame[f"price_roll{ROLL_WINDOW}"] = frame[roll_cols].mean(axis=1, skipna=True)
    # Require at least 2 of the 3 months, otherwise the "mean" is one point.
    frame.loc[frame[roll_cols].notna().sum(axis=1) < 2, f"price_roll{ROLL_WINDOW}"] = np.nan

    # How stale is the most recent available observation? Honest staleness
    # measure that a plain shift() hides.
    prev_period = frame.groupby("series_id")["period"].shift(1)
    frame["lag_gap_months"] = (
        (frame["period"] - prev_period).map(lambda x: x.n if pd.notna(x) else np.nan)
    )
    return frame


def add_derived_price_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Momentum and relative-price features, all built from lagged inputs."""
    frame = frame.copy()

    # Month-on-month and year-on-year change, measured between past months so
    # that nothing from month t enters. price_mom_lag1 is the change from t-2
    # to t-1, which is known when predicting t.
    frame["price_mom_lag1"] = frame["price_lag1"] / frame["price_lag2"] - 1
    frame["price_yoy_lag1"] = frame["price_lag1"] / frame["price_lag12"] - 1

    # Cross-sectional context: last month's median price for this commodity
    # across all markets. Lagged deliberately - using month t's cross-market
    # median would leak contemporaneous information from other markets.
    commodity_median = frame.groupby(["commodity", "period"])[TARGET].median()
    index = pd.MultiIndex.from_arrays(
        [frame["commodity"], frame["period"] - 1], names=["commodity", "period"]
    )
    frame["commodity_median_lag1"] = commodity_median.reindex(index).to_numpy()
    frame["price_vs_commodity_lag1"] = (
        frame["price_lag1"] / frame["commodity_median_lag1"]
    )

    # Series maturity: how long this market has been reporting this commodity.
    first_period = frame.groupby("series_id")["period"].transform("min")
    frame["months_since_series_start"] = (frame["period"] - first_period).map(
        lambda x: x.n if pd.notna(x) else np.nan
    )
    return frame


def add_model_transforms(frame: pd.DataFrame) -> pd.DataFrame:
    """Pre-compute log transforms used by the Gamma GLM formula.

    Done here, as plain columns, rather than as np.log() inside a patsy
    formula. A formula that calls np.log() captures its evaluation environment
    at fit time, which is fragile once the fitted model is pickled and reloaded
    somewhere else (the Streamlit app, a fresh kernel). Plain columns remove
    that failure mode entirely.
    """
    frame = frame.copy()
    frame["log_lag1"] = np.log(frame["price_lag1"])
    frame[f"log_roll{ROLL_WINDOW}"] = np.log(frame[f"price_roll{ROLL_WINDOW}"])
    # Time trend in years, so its coefficient reads as a yearly drift rate.
    frame["t_years"] = frame["t"] / 12.0
    # Numeric 0/1 twin of the is_settlement flag, for use in formulas. A bool
    # column entering a patsy formula is encoded as a categorical whose levels
    # are inferred from whatever data is present, so a prediction batch that
    # happens to be all-settlement would encode differently from training. A
    # plain numeric term cannot drift like that.
    frame["settlement"] = frame["is_settlement"].astype(int)
    return frame


def build_feature_frame(
    require: tuple[str, ...] = MODEL_REQUIRED,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load the clean data and return the modelling frame."""
    frame = load_clean()
    frame = add_series_id(frame)
    frame = add_calendar_lags(frame)
    frame = add_derived_price_features(frame)
    frame = add_model_transforms(frame)

    before = len(frame)
    # Share of true 1-month steps, measured before the filter; afterwards it
    # is 1.0 by construction and says nothing.
    true_lag_before = float((frame["lag_gap_months"] == 1).mean())
    frame = frame.dropna(subset=list(require)).reset_index(drop=True)

    if verbose:
        print(f"  rows before lag requirement : {before:,}")
        print(f"  required non-null           : {list(require)}")
        print(f"  rows after                  : {len(frame):,} "
              f"({100 * len(frame) / before:.0f}%)")
        print(f"  rows dropped                : {before - len(frame):,} "
              f"(series starts, and months whose t-1 was not observed)")
        print(f"  true 1-month steps in the clean data (pre-filter): "
              f"{100 * true_lag_before:.0f}%")
        print(f"  -> a plain groupby().shift(1) would have mixed 1-month and "
              f"3-month lags\n     in {100 * (1 - true_lag_before):.0f}% of rows "
              f"without any warning")
    return frame


# ---------------------------------------------------------------------------
# Feature groups - used for the ablation study (Part B q8)
# ---------------------------------------------------------------------------
FEATURE_SETS: dict[str, list[str]] = {
    # `lag_gap_months` is computed by add_calendar_lags() and reported, but is
    # deliberately not a feature: the default build requires price_lag1 to be
    # non-null, so month t-1 was observed and the gap is 1 for every surviving
    # row. A constant column adds nothing and would distort the ablation study
    # and the VIF table. Add it back only if you drop the price_lag1
    # requirement and model cold-start rows too.
    "lags": [
        "price_lag1", "price_lag2", "price_lag3", "price_lag12",
        f"price_roll{ROLL_WINDOW}", "price_mom_lag1", "price_yoy_lag1",
        "commodity_median_lag1", "price_vs_commodity_lag1",
    ],
    "calendar": ["month", "season", "year", "t"],
    "geography": [
        "region", "subregion", "admin1", "latitude", "longitude",
        "is_settlement",
    ],
    "commodity_identity": ["commodity", "category"],
    "market_structure": ["pricetype", "months_since_series_start"],
}

CATEGORICAL = [
    "season", "region", "subregion", "admin1", "commodity", "category",
    "pricetype",
]
BOOLEAN = ["is_settlement"]


def feature_columns(exclude_groups: tuple[str, ...] = ()) -> list[str]:
    """All feature columns, optionally dropping whole groups for an ablation."""
    cols: list[str] = []
    for group, members in FEATURE_SETS.items():
        if group in exclude_groups:
            continue
        cols.extend(members)
    return cols


def split_feature_types(columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]
    return numeric, categorical


# ---------------------------------------------------------------------------
# Leakage audit (Part B q3a)
# ---------------------------------------------------------------------------
def audit_leakage(
    frame: pd.DataFrame, columns: list[str], verbose: bool = True
) -> dict:
    """Concrete, failing checks against the leakage sources named in the exam."""
    findings: dict = {}

    banned = [c for c in config.LEAKAGE_COLUMNS if c in columns]
    findings["banned_columns_used"] = banned

    # Any numeric feature derived from price must be lag-named: a column
    # called "price_something" with no lag marker is contemporaneous by
    # default. Restricted to numeric columns because `pricetype` is a
    # categorical label (Retail/Wholesale), not a price.
    suspicious = [
        c for c in columns
        if c.startswith("price")
        and "lag" not in c
        and "roll" not in c
        and c in frame.columns
        and pd.api.types.is_numeric_dtype(frame[c])
    ]
    findings["contemporaneous_price_features"] = suspicious

    # Near-perfect correlation with the target is the empirical tell.
    numeric = [
        c for c in columns
        if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])
    ]
    correlations = (
        frame[numeric + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).abs()
    )
    findings["max_abs_correlation_with_target"] = round(float(correlations.max()), 4)
    findings["features_correlated_above_0.999"] = (
        correlations[correlations > 0.999].index.tolist()
    )

    findings["target_in_features"] = TARGET in columns
    findings["duplicate_rows"] = int(frame.duplicated().sum())

    problems = (
        bool(banned)
        or bool(suspicious)
        or bool(findings["features_correlated_above_0.999"])
        or findings["target_in_features"]
    )

    if verbose:
        print("  LEAKAGE REGISTER")
        print(f"    banned columns in feature set        : {banned or 'none'}")
        print(f"    contemporaneous price features       : {suspicious or 'none'}")
        print(f"    target present in feature set        : {findings['target_in_features']}")
        print(f"    duplicate observations               : {findings['duplicate_rows']}")
        print(f"    highest |corr| with target           : "
              f"{findings['max_abs_correlation_with_target']} "
              f"({correlations.idxmax()})")
        print(f"    features with |corr| > 0.999         : "
              f"{findings['features_correlated_above_0.999'] or 'none'}")
        print(f"    scaling/imputation before the split  : prevented by construction "
              f"(all inside the Pipeline built by build_preprocessor)")
        print(f"    -> {'PROBLEMS FOUND' if problems else 'no leakage detected'}")

    if problems:
        raise ValueError(f"Leakage audit failed: {findings}")
    return findings


# ---------------------------------------------------------------------------
# Splitting (Part B q3b, q3c)
# ---------------------------------------------------------------------------
def time_split(
    frame: pd.DataFrame, holdout_months: int = config.HOLDOUT_MONTHS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The single shared hold-out: the final `holdout_months` calendar months.

    Used identically by the baseline, the statistical model and every ML model,
    so the Part B comparison is on the same observations.
    """
    cutoff = frame["period"].max() - holdout_months
    train = frame[frame["period"] <= cutoff].copy()
    test = frame[frame["period"] > cutoff].copy()

    overlap = set(train["period"]) & set(test["period"])
    if overlap:
        raise ValueError(f"Train and test share months: {overlap}")

    return train, test


def describe_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    print(f"    train : {len(train):>7,} rows  "
          f"{train['period'].min()} -> {train['period'].max()}")
    print(f"    test  : {len(test):>7,} rows  "
          f"{test['period'].min()} -> {test['period'].max()}")
    print(f"    series in train: {train['series_id'].nunique()}  "
          f"test: {test['series_id'].nunique()}")
    unseen = set(test["series_id"]) - set(train["series_id"])
    print(f"    series appearing ONLY in test: {len(unseen)} "
          f"(cold-start cases the model must handle)")
    print(f"    months are disjoint: True (checked in time_split)")


def groups_for_cv(frame: pd.DataFrame) -> np.ndarray:
    """Group labels for GroupKFold: one group per repeated entity."""
    return frame["series_id"].to_numpy()


def demonstrate_split_inflation(
    frame: pd.DataFrame | None = None, verbose: bool = True
) -> dict:
    """Quantify how much a random split flatters the model (Part B q3c).

    The exam asks you to *explain* why random splitting would be inappropriate.
    An argument backed by a measured number is worth more than one backed by
    theory alone, so this fits the same model twice - once with the honest
    time-based hold-out, once with a random split of the same size - and
    reports both test scores.

    Returns the two MAEs and the inflation percentage.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    if frame is None:
        frame = build_feature_frame(verbose=False)

    columns = feature_columns()
    numeric, categorical = split_feature_types(columns)

    def _model() -> Pipeline:
        return Pipeline(
            [
                ("pre", build_preprocessor(numeric, categorical)),
                ("model", HistGradientBoostingRegressor(
                    random_state=config.RANDOM_SEED, max_iter=120)),
            ]
        )

    train, test = time_split(frame)
    honest_model = _model().fit(train[columns], train[TARGET])
    honest = mean_absolute_error(test[TARGET], honest_model.predict(test[columns]))

    # Same test-set size, chosen at random instead of by date.
    rnd_train, rnd_test = train_test_split(
        frame, test_size=len(test) / len(frame), random_state=config.RANDOM_SEED
    )
    rnd_model = _model().fit(rnd_train[columns], rnd_train[TARGET])
    inflated = mean_absolute_error(rnd_test[TARGET], rnd_model.predict(rnd_test[columns]))

    result = {
        "time_based_mae": round(float(honest), 1),
        "random_split_mae": round(float(inflated), 1),
        "apparent_improvement_pct": round(100 * (1 - inflated / honest), 1),
        "test_rows": int(len(test)),
    }

    if verbose:
        print(f"    time-based hold-out MAE : {honest:>8,.0f} UGX   <- honest")
        print(f"    random-split MAE        : {inflated:>8,.0f} UGX   <- flattering")
        print(f"    a random split looks {result['apparent_improvement_pct']:.0f}% "
              f"better than the model really is")
        print(f"    cause: price_lag1 is last month's price, so a random split")
        print(f"    puts adjacent months of the same series on both sides and the")
        print(f"    test answer leaks into a training row's feature vector")
    return result


# ---------------------------------------------------------------------------
# Preprocessing pipeline (fitted on training folds only -> no leakage)
# ---------------------------------------------------------------------------
def build_preprocessor(numeric: list[str], categorical: list[str]):
    """ColumnTransformer for scaling and encoding.

    Exists so that imputation, scaling and encoding are fitted inside
    cross-validation, on training folds only. Doing any of it on the full
    frame before splitting is the leakage Part B q3a asks about.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                     min_frequency=20)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 72)
    print("FEATURE CONSTRUCTION - leakage-safe and group-aware")
    print("=" * 72)

    print("\n[1] Build feature frame")
    frame = build_feature_frame()

    columns = feature_columns()
    numeric, categorical = split_feature_types(columns)
    print(f"\n[2] Feature set")
    print(f"  groups    : {list(FEATURE_SETS)}")
    print(f"  total     : {len(columns)} features "
          f"({len(numeric)} numeric, {len(categorical)} categorical)")
    for group, members in FEATURE_SETS.items():
        print(f"    {group:<20} {len(members):>2}  {', '.join(members[:4])}"
              + (" ..." if len(members) > 4 else ""))

    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SystemExit(f"FATAL: features missing from the frame: {missing}")

    print(f"\n[3] Leakage audit")
    audit_leakage(frame, columns)

    print(f"\n[4] Shared hold-out split (time-based, "
          f"last {config.HOLDOUT_MONTHS} months)")
    train, test = time_split(frame)
    describe_split(train, test)

    print(f"\n[5] Why a random split would be wrong here")
    print(f"  repeated entities (series): {frame['series_id'].nunique()}")
    print(f"  observations per series   : median "
          f"{int(frame.groupby('series_id').size().median())}")
    print(f"  Measured, not asserted:")
    demonstrate_split_inflation(frame)
    print(f"  -> use time_split() for the hold-out and GroupKFold(groups=")
    print(f"     groups_for_cv(frame)) or TimeSeriesSplit for tuning.")

    print(f"\n[6] Missingness in the final feature set (top 8)")
    nulls = frame[columns].isna().mean().sort_values(ascending=False)
    for col, share in nulls.head(8).items():
        print(f"    {col:<28} {100 * share:>5.1f}%")
    print("  handled by SimpleImputer inside the Pipeline, fitted per fold")

    print(f"\n[7] Target")
    print(f"  {TARGET}: n={len(frame):,}  min={frame[TARGET].min():,.0f}  "
          f"median={frame[TARGET].median():,.0f}  max={frame[TARGET].max():,.0f}")
    print(f"  skew raw={frame[TARGET].skew():.2f}  "
          f"skew log={np.log(frame[TARGET]).skew():.2f}  "
          f"zeros={int((frame[TARGET] <= 0).sum())}")
    print(f"  -> strictly positive, right-skewed, no zeros: Gamma GLM (log link)")

    out = config.DATA_PROCESSED / "feature_frame_preview.csv"
    frame.head(200).to_csv(out, index=False)
    print(f"\n  200-row preview written to {out.name} (for the notebook)")
    print("  features.py is a library: import it, do not rely on this report.")


if __name__ == "__main__":
    main()
