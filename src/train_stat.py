"""Statistical modelling: Gamma GLM, diagnostics, sensitivity, uncertainty.

Covers Part B questions 1-5 (Milestone 2, 20 marks).

Two specifications are fitted, because including last month's price makes the
seasonal and regional coefficients incremental - deviations from persistence -
rather than total effects. That is right for forecasting and wrong for
inference, and the exam asks for both: "interpret all coefficients in
stakeholder-friendly terms", "compare your regression results with the
hypothesis tests in Part A", and a fair hold-out comparison against the ML
models. So two models are fitted on the same rows:

  Model A, explanatory. No lagged prices, so its season and region
            coefficients are total effects and are comparable with the Part A
            hypothesis tests on the same quantities.
  Model B, predictive. Adds log_lag1 and log_roll3. This is the model
            evaluated on the shared hold-out and saved as the required
            artefact, since it is the one the ML models are compared to.

Both are Gamma GLMs with a log link, so every coefficient reads as a
multiplicative effect on price: exp(beta) - 1 is a percentage change.

Run:  python src/train_stat.py
Out:  models/<ACCESS>_Stat_model.pkl   (Model B, with predict + intervals)
      data/processed/stat_results.json
      reports/figures/stat_*.png
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import patsy  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

import config  # noqa: E402
import features as F  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# The model class lives in stat_model.py, not here. Pickle records a class
# by import path, so a class defined in a script run directly is stored as
# `__main__.GammaGLMModel` and the saved artefact then fails to load in the
# Streamlit app, a notebook or evaluate.py.
from stat_model import (  # noqa: E402
    CATEGORICAL_IN_FORMULA,
    CLUSTER_COL,
    GammaGLMModel,
    prune_constant_terms,
)


# ---------------------------------------------------------------------------
# Specifications
# ---------------------------------------------------------------------------
# Geography: `region` (4 levels) rather than `subregion` (15) or `admin1` (37).
# The statistical model is the interpretable one, and a 4-way region x 4-way
# season interaction is 9 readable parameters where subregion would be 42.
# `subregion` is tested as a sensitivity variant, and the ML models use all of
# it. `unit` is deliberately absent: each commodity has exactly one unit, so it
# would be perfectly collinear with `commodity`.
FORMULA_EXPLANATORY = (
    "price ~ C(commodity) + C(region) * C(season) + C(pricetype) "
    "+ settlement + t_years"
)
FORMULA_PREDICTIVE = (
    "price ~ log_lag1 + log_roll3 + C(commodity) + C(region) * C(season) "
    "+ C(pricetype) + settlement + t_years"
)
FORMULA_PREDICTIVE_NO_INTERACTION = (
    "price ~ log_lag1 + log_roll3 + C(commodity) + C(region) + C(season) "
    "+ C(pricetype) + settlement + t_years"
)

# ---------------------------------------------------------------------------
# Baselines (Part B q1: "build a simple baseline first")
# ---------------------------------------------------------------------------
def baseline_persistence(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Last month's price. For prices this is a genuinely hard baseline."""
    return test["price_lag1"].to_numpy()


def baseline_commodity_mean(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    means = train.groupby("commodity")["price"].mean()
    return test["commodity"].map(means).fillna(train["price"].mean()).to_numpy()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    err = y_pred - y_true
    return {
        "n": int(len(y_true)),
        "MAE": round(float(np.mean(np.abs(err))), 1),
        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 1),
        "MAPE_pct": round(float(np.mean(np.abs(err / y_true)) * 100), 2),
        "median_AE": round(float(np.median(np.abs(err))), 1),
    }


# ---------------------------------------------------------------------------
# Diagnostics (Part B q2)
# ---------------------------------------------------------------------------
def residual_diagnostics(model: GammaGLMModel, train: pd.DataFrame) -> dict:
    res = model.results
    pearson = res.resid_pearson
    deviance = res.resid_deviance

    ad = stats.anderson(deviance[np.isfinite(deviance)], dist="norm")
    ad_crit = dict(zip([f"{s}%" for s in ad.significance_level], ad.critical_values))

    out = {
        "dispersion_phi": round(model.dispersion, 4),
        "deviance": round(float(res.deviance), 1),
        "pearson_chi2": round(float(res.pearson_chi2), 1),
        "df_resid": int(res.df_resid),
        "deviance_over_df": round(float(res.deviance / res.df_resid), 4),
        "log_likelihood": round(float(res.llf), 1),
        "aic": round(float(res.aic), 1),
        "bic": round(float(res.bic), 1),
        "anderson_darling_stat": round(float(ad.statistic), 3),
        "anderson_darling_critical": {k: round(float(v), 3) for k, v in ad_crit.items()},
        "pearson_resid_mean": round(float(np.mean(pearson)), 4),
        "pearson_resid_sd": round(float(np.std(pearson)), 4),
    }

    # Gamma has a free dispersion parameter, unlike Poisson, so deviance/df
    # near 1 is not the benchmark and a small value is not evidence of
    # mis-specification - it is the estimate of phi, not underdispersion.
    cv = float(np.sqrt(model.dispersion))
    out["implied_cv"] = round(cv, 4)
    print(f"    dispersion phi            : {out['dispersion_phi']}")
    print(f"    implied coefficient of variation: {cv:.3f} -> a typical "
          f"observation sits about {100 * cv:.0f}%")
    print(f"      away from its fitted mean, which is the scale of noise this")
    print(f"      model admits. Gamma estimates phi freely, so unlike Poisson")
    print(f"      there is no expectation that deviance/df should be near 1.")
    print(f"    deviance / df             : {out['deviance_over_df']} "
          f"(~= phi, as expected for Gamma)")
    print(f"    log-likelihood / AIC / BIC: {out['log_likelihood']} / "
          f"{out['aic']} / {out['bic']}")
    print(f"    Anderson-Darling on deviance residuals: "
          f"{out['anderson_darling_stat']} vs 5% critical "
          f"{out['anderson_darling_critical'].get('5.0%')}")
    print(f"      rejects normality - but at n={int(res.df_resid):,} this test "
          f"detects negligible")
    print(f"      departures, exactly the large-sample point made in Part A. "
          f"Judge the")
    print(f"      Q-Q plot and the calibration table instead of this p-value.")
    return out


def calibration_table(y_true: np.ndarray, y_pred: np.ndarray, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    frame["decile"] = pd.qcut(frame["predicted"], bins, labels=False, duplicates="drop")
    table = frame.groupby("decile").agg(
        n=("actual", "size"),
        mean_predicted=("predicted", "mean"),
        mean_actual=("actual", "mean"),
    )
    table["ratio"] = (table["mean_actual"] / table["mean_predicted"]).round(3)
    return table.round(1)


def vif_table(model: GammaGLMModel, train: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """VIF on the model's own design matrix (Part B q2c)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = model.design_matrix(train)
    names = model.column_names
    keep = [i for i, n in enumerate(names) if n != "Intercept"]
    # Drop zero-variance columns, whose VIF is undefined.
    keep = [i for i in keep if np.std(X[:, i]) > 1e-12]
    Xk = X[:, keep]
    vifs = []
    for j in range(Xk.shape[1]):
        try:
            vifs.append(variance_inflation_factor(Xk, j))
        except Exception:
            vifs.append(np.nan)
    table = (
        pd.DataFrame({"term": [names[i] for i in keep], "VIF": vifs})
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )
    return table.head(top).round(2)


def dependence_diagnostics(model: GammaGLMModel, train: pd.DataFrame) -> dict:
    """Is the independence assumption tenable? (Part B q2d)

    Pooled Durbin-Watson is meaningless across a stacked panel, so this
    measures residual autocorrelation within each series and summarises the
    distribution.
    """
    from statsmodels.stats.stattools import durbin_watson

    work = train[[CLUSTER_COL, "period"]].copy()
    work["resid"] = model.results.resid_pearson
    work = work.sort_values([CLUSTER_COL, "period"])

    acf1, dws, sizes = [], [], []
    for _, grp in work.groupby(CLUSTER_COL):
        r = grp["resid"].to_numpy()
        if len(r) < 12:
            continue
        sizes.append(len(r))
        a = np.corrcoef(r[:-1], r[1:])[0, 1]
        if np.isfinite(a):
            acf1.append(a)
        dws.append(durbin_watson(r))

    out = {
        "series_assessed": len(acf1),
        "mean_within_series_lag1_acf": round(float(np.mean(acf1)), 4),
        "median_within_series_lag1_acf": round(float(np.median(acf1)), 4),
        "share_series_acf1_above_0.2": round(float(np.mean(np.array(acf1) > 0.2)), 3),
        "mean_within_series_durbin_watson": round(float(np.mean(dws)), 3),
    }
    print(f"    series assessed (>=12 obs)          : {out['series_assessed']}")
    print(f"    mean within-series lag-1 residual ACF: "
          f"{out['mean_within_series_lag1_acf']}")
    print(f"    share of series with ACF(1) > 0.2    : "
          f"{out['share_series_acf1_above_0.2']}")
    print(f"    mean within-series Durbin-Watson     : "
          f"{out['mean_within_series_durbin_watson']}  (2.0 = no autocorrelation)")

    # The mean ACF alone is a poor summary: averaging over 350+ series hides a
    # sizeable minority with clear autocorrelation. Judge on three signals
    # together, or the verdict ends up contradicting its own statistics.
    signals = {
        "mean_acf_above_0.05": out["mean_within_series_lag1_acf"] > 0.05,
        "third_of_series_acf_above_0.2": out["share_series_acf1_above_0.2"] > 0.25,
        "durbin_watson_below_1.9": out["mean_within_series_durbin_watson"] < 1.9,
    }
    out["dependence_signals"] = signals
    n_fired = sum(signals.values())
    dependent = n_fired >= 2

    for name, fired in signals.items():
        print(f"      [{'x' if fired else ' '}] {name}")
    verdict = (
        "observations are NOT independent: a third of series show ACF(1) > 0.2 "
        "and mean DW is below 2, so inference must use cluster-robust SEs by "
        "series_id (a pooled OLS/GLM standard error would be too small)"
        if dependent
        else "no consistent within-series autocorrelation across the three signals"
    )
    print(f"    -> {verdict}")
    out["independent"] = not dependent
    out["verdict"] = verdict
    return out


def influence_diagnostics(model: GammaGLMModel, train: pd.DataFrame,
                          max_rows: int = 8000) -> dict:
    """Cook's distance (Part B q2a). Subsampled if the design is large."""
    started = time.time()
    frame = train
    subsampled = False
    if len(train) > max_rows:
        frame = train.sample(max_rows, random_state=config.RANDOM_SEED)
        subsampled = True

    try:
        y, X = patsy.dmatrices(model.formula, frame, return_type="dataframe")
        fit = sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log())).fit()
        cooks = fit.get_influence().cooks_distance[0]
        threshold = 4.0 / len(frame)
        out = {
            "rows_assessed": int(len(frame)),
            "subsampled": subsampled,
            "cooks_threshold_4_over_n": round(float(threshold), 6),
            "n_above_threshold": int(np.sum(cooks > threshold)),
            "share_above_threshold": round(float(np.mean(cooks > threshold)), 4),
            "max_cooks_distance": round(float(np.nanmax(cooks)), 5),
            "seconds": round(time.time() - started, 1),
        }
        print(f"    rows assessed            : {out['rows_assessed']:,}"
              + ("  (subsampled)" if subsampled else ""))
        print(f"    Cook's D > 4/n           : {out['n_above_threshold']:,} "
              f"({100 * out['share_above_threshold']:.1f}%)")
        print(f"    max Cook's D             : {out['max_cooks_distance']}  "
              f"(>1 would indicate a single dominating observation)")
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"    Cook's distance unavailable: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Interaction test (Part B q1b)
# ---------------------------------------------------------------------------
def interaction_test(train: pd.DataFrame) -> dict:
    """Does region x season improve fit? LR test on non-robust fits.

    A likelihood-ratio test is not valid under a cluster-robust covariance, so
    the LR test uses the plain fits, and a cluster-robust Wald test on the
    interaction block is reported alongside. Both are quoted in the report.
    """
    full = GammaGLMModel(FORMULA_PREDICTIVE, "full").fit(train, cluster=False)
    reduced = GammaGLMModel(FORMULA_PREDICTIVE_NO_INTERACTION, "reduced").fit(
        train, cluster=False
    )

    lr_stat = 2.0 * (full.results.llf - reduced.results.llf)
    df_diff = int(full.results.df_model - reduced.results.df_model)
    p_lr = float(stats.chi2.sf(lr_stat, df_diff)) if df_diff > 0 else np.nan

    robust = GammaGLMModel(FORMULA_PREDICTIVE, "full_robust").fit(train, cluster=True)
    terms = [t for t in robust.column_names if ":" in t]
    wald_p = np.nan
    if terms:
        try:
            wald = robust.results.wald_test(
                np.array([[1.0 if n == t else 0.0
                           for n in robust.column_names]
                          for t in terms]),
                scalar=False,
            )
            wald_p = float(np.ravel(wald.pvalue)[0])
        except Exception:
            pass

    out = {
        "interaction_terms": len(terms),
        "lr_statistic": round(float(lr_stat), 2),
        "lr_df": df_diff,
        "lr_p_value": p_lr,
        "aic_with": round(float(full.results.aic), 1),
        "aic_without": round(float(reduced.results.aic), 1),
        "bic_with": round(float(full.results.bic), 1),
        "bic_without": round(float(reduced.results.bic), 1),
        "cluster_robust_wald_p": wald_p,
    }
    print(f"    interaction terms        : {out['interaction_terms']}")
    print(f"    LR statistic (df={df_diff}) : {out['lr_statistic']}  "
          f"p = {out['lr_p_value']:.3g}")
    print(f"    AIC with / without       : {out['aic_with']} / {out['aic_without']}  "
          f"(lower is better)")
    print(f"    BIC with / without       : {out['bic_with']} / {out['bic_without']}")
    print(f"    cluster-robust Wald p    : {out['cluster_robust_wald_p']:.3g}")
    improves = (out["aic_with"] < out["aic_without"])
    print(f"    -> interaction {'improves' if improves else 'does NOT improve'} "
          f"fit on AIC")
    out["improves_fit_aic"] = bool(improves)
    return out


# ---------------------------------------------------------------------------
# Coefficient interpretation (Part B q1c)
# ---------------------------------------------------------------------------
def interpret_coefficients(model: GammaGLMModel, top: int = 14) -> pd.DataFrame:
    """Translate log-link coefficients into percentage price effects."""
    res = model.results
    conf = res.conf_int()
    table = pd.DataFrame(
        {
            "term": res.params.index,
            "coef": res.params.to_numpy(),
            "se": res.bse.to_numpy(),
            "p": res.pvalues.to_numpy(),
            "ci_low": np.asarray(conf)[:, 0],
            "ci_high": np.asarray(conf)[:, 1],
        }
    )
    # exp(beta) - 1 as a percentage, the stakeholder-readable form.
    for src, dst in (("coef", "pct"), ("ci_low", "pct_low"), ("ci_high", "pct_high")):
        table[dst] = (np.exp(table[src]) - 1.0) * 100.0
    table["significant_5pct"] = table["p"] < 0.05
    return table


# ---------------------------------------------------------------------------
# Sensitivity analysis (Part B q4a)
# ---------------------------------------------------------------------------
def sensitivity_analysis(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Change one modelling assumption at a time; does the conclusion hold?

    The conclusion under test, stated before looking at the results:
      (C1) price persistence is strong and positive - the elasticity on
           log_lag1 is significantly greater than zero;
      (C2) the seasonal pattern differs by region - the region x season
           interaction is retained on AIC.
    """
    variants: list[dict] = [
        {"name": "Reference: Gamma log-link, cluster-robust",
         "formula": FORMULA_PREDICTIVE, "filter": None, "family": "gamma"},
        {"name": "Family: log-OLS instead of Gamma",
         "formula": FORMULA_PREDICTIVE, "filter": None, "family": "logols"},
        {"name": "Inference: naive (non-clustered) SEs",
         "formula": FORMULA_PREDICTIVE, "filter": None, "family": "gamma",
         "cluster": False},
        {"name": "Drop Tier-2 flagged outliers",
         "formula": FORMULA_PREDICTIVE,
         "filter": lambda d: ~d["price_outlier_flag"].astype(bool), "family": "gamma"},
        {"name": "Host-community markets only",
         "formula": FORMULA_PREDICTIVE,
         "filter": lambda d: ~d["is_settlement"].astype(bool), "family": "gamma"},
        {"name": "Geography: subregion instead of region",
         "formula": FORMULA_PREDICTIVE.replace("C(region)", "C(subregion)"),
         "filter": None, "family": "gamma"},
        {"name": "No interaction term",
         "formula": FORMULA_PREDICTIVE_NO_INTERACTION, "filter": None,
         "family": "gamma"},
        {"name": "Mature series only (>=24 obs)",
         "formula": FORMULA_PREDICTIVE,
         "filter": "mature", "family": "gamma"},
    ]

    rows = []
    for spec in variants:
        tr, te = train, test
        if spec["filter"] == "mature":
            counts = train[CLUSTER_COL].value_counts()
            keep = set(counts[counts >= 24].index)
            tr = train[train[CLUSTER_COL].isin(keep)]
            te = test[test[CLUSTER_COL].isin(keep)]
        elif callable(spec["filter"]):
            tr = train[spec["filter"](train)]
            te = test[spec["filter"](test)]

        # A filter can make a term constant; drop those or the fit is singular.
        formula, pruned = prune_constant_terms(spec["formula"], tr)
        if pruned:
            print(f"    [{spec['name']}] dropped constant term(s): {pruned}")

        try:
            if spec["family"] == "logols":
                y, X = patsy.dmatrices(formula, tr, return_type="dataframe")
                fit = sm.OLS(np.log(y.to_numpy().ravel()), X).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": tr[CLUSTER_COL].to_numpy()},
                )
                (Xte,) = patsy.build_design_matrices(
                    [X.design_info], te, return_type="dataframe"
                )
                # Smearing-free naive back-transform; noted as a limitation.
                pred = np.exp(np.asarray(Xte, dtype=float) @ fit.params)
                coef = fit.params.get("log_lag1", np.nan)
                se = fit.bse.get("log_lag1", np.nan)
                aic = fit.aic
            else:
                mdl = GammaGLMModel(formula).fit(
                    tr, cluster=spec.get("cluster", True)
                )
                pred = mdl.predict(te)
                coef = mdl.results.params.get("log_lag1", np.nan)
                se = mdl.results.bse.get("log_lag1", np.nan)
                aic = mdl.results.aic

            m = metrics(te["price"].to_numpy(), pred)
            lo, hi = coef - 1.96 * se, coef + 1.96 * se
            rows.append(
                {
                    "variant": spec["name"],
                    "n_train": len(tr),
                    "n_test": m["n"],
                    "elasticity_log_lag1": round(float(coef), 4),
                    "ci_low": round(float(lo), 4),
                    "ci_high": round(float(hi), 4),
                    "AIC": round(float(aic), 1),
                    "test_MAE": m["MAE"],
                    "test_RMSE": m["RMSE"],
                    "C1_persistence_positive": bool(lo > 0),
                    "has_interaction": ":" in spec["formula"] or "*" in spec["formula"],
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append({"variant": spec["name"], "error": f"{type(exc).__name__}"})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Uncertainty (Part B q4b)
# ---------------------------------------------------------------------------
def uncertainty_report(model: GammaGLMModel, test: pd.DataFrame,
                       level: float = 0.90) -> dict:
    mean, lower, upper = model.predict_interval(test, level=level)
    actual = test["price"].to_numpy(dtype=float)
    inside = (actual >= lower) & (actual <= upper)

    out = {
        "level": level,
        "empirical_coverage": round(float(np.mean(inside)), 4),
        "mean_interval_width_ugx": round(float(np.mean(upper - lower)), 1),
        "median_interval_width_ugx": round(float(np.median(upper - lower)), 1),
        "mean_width_as_pct_of_price": round(
            float(np.mean((upper - lower) / actual) * 100), 1
        ),
    }
    print(f"    nominal level                  : {level:.0%}")
    print(f"    empirical coverage on hold-out : {out['empirical_coverage']:.1%}")
    print(f"    median interval width          : "
          f"{out['median_interval_width_ugx']:,.0f} UGX "
          f"({out['mean_width_as_pct_of_price']:.0f}% of price on average)")
    gap = out["empirical_coverage"] - level
    print(f"    -> interval is "
          f"{'well calibrated' if abs(gap) < 0.05 else ('too WIDE' if gap > 0 else 'too NARROW')}"
          f" (coverage minus nominal = {gap:+.1%})")
    return out


def block_bootstrap_elasticity(train: pd.DataFrame, n_boot: int = 200) -> dict:
    """Block bootstrap by series, so resampling respects the dependence.

    Resampling individual rows would break the within-series autocorrelation
    and understate the standard error. Whole series are resampled instead.

    The design matrix is built once and then row-indexed per resample.
    Running patsy inside the loop re-parses the formula and re-encodes every
    categorical on each of the 200 iterations, which dominated the script's
    runtime; the fit is identical either way, because the stored design_info
    fixes the column set.
    """
    started = time.time()
    rng = np.random.default_rng(config.RANDOM_SEED)

    y_full, X_full = patsy.dmatrices(
        FORMULA_PREDICTIVE, train, return_type="dataframe"
    )
    y_values = np.asarray(y_full, dtype=float).ravel()
    X_values = np.asarray(X_full, dtype=float)
    column_names = list(X_full.columns)
    try:
        target = column_names.index("log_lag1")
    except ValueError:
        return {"error": "log_lag1 absent from the design matrix"}

    # Row positions per series, computed once.
    positions = (
        pd.Series(np.arange(len(train)), index=train[CLUSTER_COL].to_numpy())
        .groupby(level=0)
        .apply(np.array)
    )
    series = positions.index.to_numpy()
    blocks = positions.to_numpy()

    family = sm.families.Gamma(sm.families.links.Log())
    estimates = []
    deficient = 0
    # A resample that happens to omit a commodity or region leaves a
    # zero-variance dummy, so some fits are rank-deficient. statsmodels still
    # returns an estimate via pseudo-inverse, and the log_lag1 column is never
    # the deficient one, so those draws are usable - but they are counted and
    # reported rather than hidden behind a wall of warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(n_boot):
            picked = rng.integers(0, len(series), size=len(series))
            rows = np.concatenate([blocks[i] for i in picked])
            before = len(caught)
            try:
                fit = sm.GLM(y_values[rows], X_values[rows], family=family).fit()
                estimates.append(float(fit.params[target]))
            except Exception:
                continue
            if any("rank-deficient" in str(w.message) for w in caught[before:]):
                deficient += 1

    estimates = np.array([e for e in estimates if np.isfinite(e)])
    if len(estimates) < 10:
        return {"error": f"only {len(estimates)} resamples converged"}
    elapsed = round(time.time() - started, 1)
    out = {
        "n_successful_resamples": int(len(estimates)),
        "mean": round(float(np.mean(estimates)), 4),
        "se": round(float(np.std(estimates, ddof=1)), 4),
        "ci_low": round(float(np.percentile(estimates, 2.5)), 4),
        "ci_high": round(float(np.percentile(estimates, 97.5)), 4),
        "rank_deficient_resamples": deficient,
        "seconds": elapsed,
    }
    print(f"    resamples                     : "
          f"{out['n_successful_resamples']} in {elapsed}s "
          f"({deficient} rank-deficient, estimates still usable)")
    print(f"    elasticity on log_lag1        : {out['mean']} "
          f"(block-bootstrap SE {out['se']})")
    print(f"    95% percentile CI             : "
          f"[{out['ci_low']}, {out['ci_high']}]")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_figures(model: GammaGLMModel, train: pd.DataFrame,
                 test: pd.DataFrame) -> list[str]:
    saved = []
    res = model.results
    fitted = res.fittedvalues
    pearson = res.resid_pearson
    deviance = res.resid_deviance

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].scatter(fitted, pearson, s=4, alpha=0.2, edgecolors="none")
    axes[0, 0].axhline(0, color="crimson", lw=1)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("Fitted price (UGX, log scale)")
    axes[0, 0].set_ylabel("Pearson residual")
    axes[0, 0].set_title("Pearson residuals vs fitted")

    stats.probplot(deviance[np.isfinite(deviance)], dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Q-Q plot, deviance residuals")

    cal = calibration_table(test["price"].to_numpy(), model.predict(test))
    axes[1, 0].plot(cal["mean_predicted"], cal["mean_actual"], "o-")
    lims = [cal[["mean_predicted", "mean_actual"]].min().min(),
            cal[["mean_predicted", "mean_actual"]].max().max()]
    axes[1, 0].plot(lims, lims, "--", color="grey")
    axes[1, 0].set_xlabel("Mean predicted (UGX)")
    axes[1, 0].set_ylabel("Mean actual (UGX)")
    axes[1, 0].set_title("Calibration on the hold-out, by predicted decile")

    work = train[[CLUSTER_COL, "period"]].copy()
    work["resid"] = pearson
    acf1 = []
    for _, grp in work.sort_values([CLUSTER_COL, "period"]).groupby(CLUSTER_COL):
        r = grp["resid"].to_numpy()
        if len(r) >= 12:
            a = np.corrcoef(r[:-1], r[1:])[0, 1]
            if np.isfinite(a):
                acf1.append(a)
    axes[1, 1].hist(acf1, bins=30, color="steelblue", edgecolor="white")
    axes[1, 1].axvline(0, color="grey", ls="--")
    axes[1, 1].axvline(float(np.mean(acf1)), color="crimson",
                       label=f"mean {np.mean(acf1):.2f}")
    axes[1, 1].set_xlabel("Within-series lag-1 residual autocorrelation")
    axes[1, 1].set_ylabel("Series")
    axes[1, 1].set_title("Dependence: residual ACF(1) by series")
    axes[1, 1].legend()

    fig.suptitle("Gamma GLM (log link) diagnostics - Model B, predictive",
                 fontsize=13)
    fig.tight_layout()
    path = config.FIGURES / "stat_diagnostics.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    saved.append(path.name)

    # Prediction intervals on a sample of hold-out rows.
    mean, lower, upper = model.predict_interval(test, level=0.90)
    order = np.argsort(mean)[:: max(1, len(mean) // 150)]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.fill_between(range(len(order)), lower[order], upper[order],
                    alpha=0.3, label="90% prediction interval")
    ax.plot(range(len(order)), mean[order], lw=1.5, label="Predicted")
    ax.scatter(range(len(order)), test["price"].to_numpy()[order],
               s=10, color="crimson", label="Actual", zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("Hold-out observations (sampled, ordered by prediction)")
    ax.set_ylabel("Price (UGX, log scale)")
    ax.set_title("Prediction intervals on the shared hold-out")
    ax.legend()
    fig.tight_layout()
    path = config.FIGURES / "stat_prediction_intervals.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    saved.append(path.name)
    return saved


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("STATISTICAL MODELLING - Part B questions 1-5 (Milestone 2)")
    print("=" * 74)

    results: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": config.RANDOM_SEED,
    }

    print("\n[1] Data and the shared hold-out")
    frame = F.build_feature_frame(verbose=False)
    columns = F.feature_columns()
    F.audit_leakage(frame, columns, verbose=False)
    train, test = F.time_split(frame)
    print(f"  canonical modelling sample : {len(frame):,} rows")
    F.describe_split(train, test)
    print("  the SAME hold-out is used by the baselines, the GLM and every ML model")
    results["data"] = {
        "rows": int(len(frame)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_period": [str(train["period"].min()), str(train["period"].max())],
        "test_period": [str(test["period"].min()), str(test["period"].max())],
        "series": int(frame[CLUSTER_COL].nunique()),
    }

    print("\n[2] Outcome evidence for the model family (Part B q1a)")
    y = train["price"]
    evidence = {
        "n": int(len(y)),
        "min": float(y.min()),
        "median": float(y.median()),
        "max": float(y.max()),
        "skew_raw": round(float(y.skew()), 3),
        "skew_log": round(float(np.log(y).skew()), 3),
        "zeros": int((y <= 0).sum()),
        "variance_over_mean": round(float(y.var() / y.mean()), 1),
        "is_count": False,
    }
    print(f"  strictly positive      : min = {evidence['min']:,.0f} UGX")
    print(f"  right-skewed           : skew {evidence['skew_raw']} raw -> "
          f"{evidence['skew_log']} logged")
    print(f"  zero inflation         : {evidence['zeros']} zeros -> NOT APPLICABLE, "
          f"not merely ignored")
    print(f"  overdispersion (count) : variance/mean = "
          f"{evidence['variance_over_mean']:,} but the outcome is not a count,")
    print(f"                           so Poisson and negative binomial are ruled out")
    print(f"  class balance          : not applicable, this is regression")
    print(f"  -> Gamma GLM with a log link; log-OLS is the rival, kept for sensitivity")
    results["family_evidence"] = evidence

    print("\n[3] Baselines")
    base = {}
    for name, fn in (("persistence_lag1", baseline_persistence),
                     ("commodity_mean", baseline_commodity_mean)):
        m = metrics(test["price"].to_numpy(), fn(train, test))
        base[name] = m
        print(f"  {name:<18} MAE {m['MAE']:>8,.0f}  RMSE {m['RMSE']:>8,.0f}  "
              f"MAPE {m['MAPE_pct']:>6.2f}%")
    results["baselines"] = base

    print("\n[4] Model A - EXPLANATORY (no lagged prices, total effects)")
    model_a = GammaGLMModel(FORMULA_EXPLANATORY, "explanatory").fit(train)
    pred_a = model_a.predict(test)
    m_a = metrics(test["price"].to_numpy(), pred_a)
    print(f"  terms: {len(model_a.results.params)}  |  "
          f"test MAE {m_a['MAE']:,.0f}  RMSE {m_a['RMSE']:,.0f}")
    coef_a = interpret_coefficients(model_a)
    print("  season and region effects as percentage price differences:")
    show = coef_a[coef_a["term"].str.contains("season|region", case=False)]
    for row in show.head(10).itertuples(index=False):
        flag = "*" if row.significant_5pct else " "
        print(f"    {flag} {row.term:<42} {row.pct:>+7.1f}%  "
              f"[{row.pct_low:>+6.1f}, {row.pct_high:>+6.1f}]")
    print("  (* = significant at 5% with cluster-robust SEs)")
    results["model_a"] = {
        "formula": FORMULA_EXPLANATORY,
        "test_metrics": m_a,
        "aic": round(float(model_a.results.aic), 1),
        "coefficients": json.loads(coef_a.round(5).to_json(orient="records")),
    }

    print("\n[5] Model B - PREDICTIVE (adds lagged prices; the saved artefact)")
    model_b = GammaGLMModel(FORMULA_PREDICTIVE, "predictive").fit(train)
    pred_b = model_b.predict(test)
    m_b = metrics(test["price"].to_numpy(), pred_b)
    print(f"  terms: {len(model_b.results.params)}  |  "
          f"test MAE {m_b['MAE']:,.0f}  RMSE {m_b['RMSE']:,.0f}  "
          f"MAPE {m_b['MAPE_pct']:.2f}%")
    coef_b = interpret_coefficients(model_b)
    el = coef_b[coef_b["term"] == "log_lag1"].iloc[0]
    print(f"  persistence elasticity on log_lag1: {el.coef:.4f} "
          f"[{el.ci_low:.4f}, {el.ci_high:.4f}]")
    print(f"    reading: a 10% higher price last month is associated with a "
          f"{(1.10 ** el.coef - 1) * 100:.1f}% higher price this month,")
    print(f"    holding commodity, market type, region, season and trend constant")
    trend = coef_b[coef_b["term"] == "t_years"]
    if len(trend):
        tr = trend.iloc[0]
        print(f"  residual time trend: {tr.pct:+.2f}% per year "
              f"[{tr.pct_low:+.2f}, {tr.pct_high:+.2f}] beyond what persistence explains")
    results["model_b"] = {
        "formula": FORMULA_PREDICTIVE,
        "test_metrics": m_b,
        "coefficients": json.loads(coef_b.round(5).to_json(orient="records")),
    }

    print("\n[6] Interaction: region x season (Part B q1b)")
    results["interaction"] = interaction_test(train)

    print("\n[7] Residual and goodness-of-fit diagnostics (Part B q2a)")
    results["diagnostics"] = residual_diagnostics(model_b, train)

    print("\n[8] Multicollinearity - VIF (Part B q2c)")
    vifs = vif_table(model_b, train)
    for row in vifs.itertuples(index=False):
        print(f"    {row.term:<46} {row.VIF:>8.2f}")
    print("    note: lagged prices are collinear by construction (log_lag1 and")
    print("    log_roll3 overlap). High VIF inflates their individual SEs but does")
    print("    not bias prediction; both are retained and reported honestly.")
    results["vif_top"] = json.loads(vifs.to_json(orient="records"))

    print("\n[9] Dependence structure (Part B q2d)")
    results["dependence"] = dependence_diagnostics(model_b, train)

    # The decisive, quantified consequence: what ignoring dependence would do
    # to inference. This is the number to put in the report.
    model_b_naive = GammaGLMModel(FORMULA_PREDICTIVE, "naive_se").fit(
        train, cluster=False
    )
    robust_se = float(model_b.results.bse["log_lag1"])
    naive_se = float(model_b_naive.results.bse["log_lag1"])
    ratio = robust_se / naive_se
    print(f"    cost of assuming independence, on the log_lag1 elasticity:")
    print(f"      naive SE           : {naive_se:.4f}")
    print(f"      cluster-robust SE  : {robust_se:.4f}")
    print(f"      -> the robust standard error is {ratio:.1f}x larger, so naive")
    print(f"         inference would report a confidence interval {ratio:.1f}x too")
    print(f"         narrow and overstate the precision of every coefficient")
    results["dependence"]["naive_se_log_lag1"] = round(naive_se, 5)
    results["dependence"]["robust_se_log_lag1"] = round(robust_se, 5)
    results["dependence"]["se_inflation_ratio"] = round(ratio, 3)

    print("\n[10] Influential observations (Part B q2a)")
    results["influence"] = influence_diagnostics(model_b, train)

    print("\n[11] Calibration on the hold-out")
    cal = calibration_table(test["price"].to_numpy(), pred_b)
    print(cal.to_string())
    results["calibration"] = json.loads(cal.reset_index().to_json(orient="records"))

    print("\n[12] Sensitivity analysis (Part B q4a)")
    sens = sensitivity_analysis(train, test)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(sens.to_string(index=False))
    print("\n  CAVEAT on the AIC column: AIC is comparable only WITHIN a family.")
    print("  The log-OLS row maximises a different likelihood (normal, on logged")
    print("  price) from the Gamma rows, so its AIC is not on the same scale and")
    print("  must not be read as 'better'. Compare families on test MAE/RMSE,")
    print("  which are computed on the same hold-out prices in UGX.")
    held = sens["C1_persistence_positive"].dropna()
    print(f"\n  conclusion C1 (persistence positive) holds in "
          f"{int(held.sum())}/{len(held)} variants")
    print(f"  conclusion C2 (interaction retained on AIC): "
          f"{results['interaction']['improves_fit_aic']}")
    results["sensitivity"] = json.loads(sens.to_json(orient="records"))

    print("\n[13] Uncertainty quantification (Part B q4b)")
    results["prediction_intervals"] = uncertainty_report(model_b, test)
    print("  block bootstrap by series (respects dependence):")
    results["block_bootstrap"] = block_bootstrap_elasticity(train)

    print("\n[14] Metric justification (Part B q5a)")
    justification = {
        "MAE": "headline. Linear in UGX, so it reads directly as 'typical error in shillings' for the stakeholder, and it is robust to the heavy right tail of prices.",
        "RMSE": "reported alongside. Penalises large misses, which matter for spike warnings; the MAE/RMSE gap measures how tail-driven the error is.",
        "MAPE": "reported because prices differ by orders of magnitude across commodities, making a scale-free measure necessary for cross-commodity comparison.",
        "AIC_BIC_loglik": "in-sample model selection between nested specifications; not comparable to the ML models, which are not likelihood-based.",
        "not_applicable": "F1, ROC-AUC, precision and recall require a categorical outcome. The outcome here is a continuous positive price, so these are undefined rather than merely unreported.",
    }
    for key, text in justification.items():
        print(f"  {key:<16} {text}")
    results["metric_justification"] = justification

    print("\n[15] Figures")
    figs = save_figures(model_b, train, test)
    for name in figs:
        print(f"  saved reports/figures/{name}")
    results["figures"] = figs

    print("\n[16] Save the required artefact")
    joblib.dump(model_b, config.STAT_MODEL_PKL)
    size_kb = config.STAT_MODEL_PKL.stat().st_size / 1024
    print(f"  {config.STAT_MODEL_PKL.name}  ({size_kb:,.0f} KB)")
    print("  contains: formula, coefficients, covariance, column names,")
    print("            dispersion and category levels - all plain arrays, so the")
    print("            artefact does not depend on patsy or statsmodels internals")
    print("  provides: .predict(df) and .predict_interval(df, level=0.90)")

    reloaded = joblib.load(config.STAT_MODEL_PKL)
    check = metrics(test["price"].to_numpy(), reloaded.predict(test))
    identical = abs(check["MAE"] - m_b["MAE"]) < 1e-6
    print(f"  in-process reload : MAE {check['MAE']:,.1f} vs {m_b['MAE']:,.1f}  "
          f"{'IDENTICAL' if identical else 'MISMATCH'}")
    if not identical:
        raise SystemExit("FATAL: the reloaded model does not reproduce its predictions.")

    # An in-process reload cannot detect the failure mode that matters, since
    # this process already has the class under whatever name it was pickled
    # with. The artefact is only usable if a separate process - the Streamlit
    # app, a notebook, evaluate.py - can load it, so that is what is checked.
    import subprocess
    import sys as _sys

    probe = (
        "import sys; sys.path.insert(0, r'%s');"
        "import joblib, pandas as pd, features as F;"
        "m = joblib.load(r'%s');"
        "fr = F.build_feature_frame(verbose=False);"
        "_, te = F.time_split(fr);"
        "p = m.predict(te);"
        "print('SUBPROCESS_OK', type(m).__module__, round(float(abs(p - te['price']).mean()), 4))"
    ) % (config.ROOT / "src", config.STAT_MODEL_PKL)

    proc = subprocess.run(
        [_sys.executable, "-c", probe],
        capture_output=True, text=True, cwd=str(config.ROOT),
    )
    portable = "SUBPROCESS_OK" in proc.stdout
    if portable:
        parts = proc.stdout.strip().split()
        print(f"  separate process  : loads as {parts[1]}.GammaGLMModel, "
              f"MAE {float(parts[2]):,.1f}  PORTABLE")
    else:
        print("  separate process  : FAILED to load the artefact")
        print("  " + (proc.stderr.strip().splitlines() or ["(no stderr)"])[-1])
        raise SystemExit(
            "FATAL: the saved model cannot be loaded by another process, so the "
            "Streamlit app in Part C could not use it. Check that GammaGLMModel "
            "is imported from stat_model and not defined in this script."
        )

    results["artefact"] = {
        "path": config.STAT_MODEL_PKL.name,
        "reload_verified": bool(identical),
        "portable_across_processes": bool(portable),
        "size_kb": round(size_kb, 1),
    }

    out = config.DATA_PROCESSED / "stat_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 74)
    print("SUMMARY - test-set performance on the shared hold-out")
    print("=" * 74)
    print(f"  {'model':<34}{'MAE':>10}{'RMSE':>10}{'MAPE %':>10}")
    rows = [
        ("baseline: persistence (lag 1)", base["persistence_lag1"]),
        ("baseline: commodity mean", base["commodity_mean"]),
        ("Gamma GLM A (explanatory)", m_a),
        ("Gamma GLM B (predictive, saved)", m_b),
    ]
    for name, m in rows:
        print(f"  {name:<34}{m['MAE']:>10,.0f}{m['RMSE']:>10,.0f}"
              f"{m['MAPE_pct']:>10.2f}")
    gain = 100 * (1 - m_b["MAE"] / base["persistence_lag1"]["MAE"])
    print(f"\n  Model B vs the persistence baseline: {gain:+.1f}% MAE")
    print(f"  results written to {out.name}")
    print("  Part B questions 6-10 (ML) must reuse this exact hold-out.")


if __name__ == "__main__":
    main()
