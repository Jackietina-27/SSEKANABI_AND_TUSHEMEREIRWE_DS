"""Machine learning modelling and comparison (Part B q6-10, Milestone 3).

Reuses the same hold-out as train_stat.py, enforced by
features.MODEL_REQUIRED, so the baseline / statistical / ML comparison in
question 9 is on identical test observations.

Run:  python src/train_ml.py
Out:  models/<ACCESS>_ML_model.pkl
      models/<ACCESS>_recommended_model.pkl
      data/processed/ml_results.json
      reports/figures/ml_*.png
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

from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import (  # noqa: E402
    SelectFromModel,
    SelectKBest,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import GroupKFold, RandomizedSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

import config  # noqa: E402
import cv as CV  # noqa: E402
import features as F  # noqa: E402
from train_stat import metrics  # noqa: E402  (one definition, used everywhere)

warnings.filterwarnings("ignore", category=UserWarning)

SEED = config.RANDOM_SEED


# ---------------------------------------------------------------------------
# Candidate models (Part B q6a)
# ---------------------------------------------------------------------------
def build_models(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    """Four learners spanning the bias-variance and interpretability range.

    All four ship with scikit-learn, so the environment needs no extra
    dependency. Two are ensembles, satisfying "at least three models including
    one ensemble" with margin.
    """
    def pipe(estimator) -> Pipeline:
        return Pipeline(
            [
                ("pre", F.build_preprocessor(numeric, categorical)),
                ("model", estimator),
            ]
        )

    return {
        "ridge": pipe(Ridge(alpha=1.0, random_state=SEED)),
        "decision_tree": pipe(
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=20, random_state=SEED)
        ),
        "random_forest": pipe(
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED
            )
        ),
        "hist_gradient_boosting": pipe(
            HistGradientBoostingRegressor(max_iter=300, random_state=SEED)
        ),
    }


MODEL_NOTES = {
    "ridge": {
        "why": "Regularised linear benchmark. With log-lagged prices among the features it is close to the Gamma GLM in spirit, so it isolates how much of any ML gain comes from non-linearity rather than from the feature set.",
        "strengths": "Fast, stable, coefficients inspectable, no tuning cliff.",
        "weaknesses": "Cannot represent interactions or thresholds unless they are hand-built; sensitive to the scaling it is given.",
        "versus": "Chosen over plain OLS because the one-hot design is wide and collinear (VIF above 40 on the lag block); over Lasso because the aim here is a benchmark, not selection.",
    },
    "decision_tree": {
        "why": "Single tree, as the interpretable non-linear reference point and the component the forest and boosting ensembles are built from.",
        "strengths": "Captures thresholds and interactions automatically; a depth-limited tree can be read by a non-technical stakeholder.",
        "weaknesses": "High variance - small data changes alter the splits; step-function predictions are poor for smooth price levels.",
        "versus": "Kept deliberately shallow (depth 12) so it stays readable; a deeper tree would merely approximate the forest with worse accuracy.",
    },
    "random_forest": {
        "why": "Bagging ensemble. Averages many decorrelated deep trees, which directly addresses the single tree's variance problem.",
        "strengths": "Strong default accuracy, robust to outliers and monotone transforms, gives impurity and permutation importances.",
        "weaknesses": "Large memory footprint, slow to predict relative to a GLM, and cannot extrapolate beyond the price range it was trained on - a real limitation during an inflation shock.",
        "versus": "Chosen over extra-trees because the extra randomisation buys little on a panel this size; over bagged linear models because the non-linearity is the point.",
    },
    "hist_gradient_boosting": {
        "why": "Boosting ensemble. Fits residuals sequentially, usually the strongest tabular learner at this sample size, and the histogram implementation handles 20k+ rows quickly.",
        "strengths": "Best expected accuracy, native missing-value handling, fast fitting.",
        "weaknesses": "More hyperparameters to get wrong, easier to overfit without proper CV, least interpretable of the four.",
        "versus": "Chosen over XGBoost/LightGBM because it is already installed and performs comparably at this scale, keeping requirements.txt minimal and the project reproducible.",
    },
}


# ---------------------------------------------------------------------------
# Evaluation on the shared hold-out
# ---------------------------------------------------------------------------
def evaluate_models(
    models: dict[str, Pipeline],
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    rows, fitted = [], {}
    for name, model in models.items():
        started = time.time()
        model.fit(train[columns], train["price"])
        fit_seconds = time.time() - started

        started = time.time()
        pred = model.predict(test[columns])
        predict_ms = (time.time() - started) * 1000

        m = metrics(test["price"].to_numpy(), pred)
        rows.append(
            {
                "model": name,
                **{k: v for k, v in m.items() if k != "n"},
                "fit_seconds": round(fit_seconds, 2),
                "predict_ms_per_1k": round(predict_ms / len(test) * 1000, 2),
            }
        )
        fitted[name] = model
        print(f"    {name:<24} MAE {m['MAE']:>7,.0f}  RMSE {m['RMSE']:>7,.0f}  "
              f"MAPE {m['MAPE_pct']:>6.2f}%  fit {fit_seconds:>6.2f}s")
    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True), fitted


# ---------------------------------------------------------------------------
# Feature selection (Part B q6b)
# ---------------------------------------------------------------------------
def feature_selection_study(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    numeric: list[str],
    categorical: list[str],
    base_estimator,
) -> pd.DataFrame:
    """One filter method and one embedded method, compared on the hold-out.

    Both selectors sit inside the pipeline, after preprocessing, so selection
    is fitted on training data only. Selecting features on the full dataset
    first leaks the test rows and would invalidate the comparison.
    """
    rows = []

    def run(label: str, steps: list) -> None:
        started = time.time()
        pipe = Pipeline(steps)
        pipe.fit(train[columns], train["price"])
        pred = pipe.predict(test[columns])
        m = metrics(test["price"].to_numpy(), pred)

        n_kept = None
        for _, step in pipe.steps:
            if hasattr(step, "get_support"):
                n_kept = int(step.get_support().sum())
        rows.append(
            {
                "variant": label,
                "features_used": n_kept,
                "MAE": m["MAE"],
                "RMSE": m["RMSE"],
                "fit_seconds": round(time.time() - started, 2),
            }
        )
        print(f"    {label:<42} features {str(n_kept):>5}  "
              f"MAE {m['MAE']:>7,.0f}  ({rows[-1]['fit_seconds']}s)")

    n_encoded = F.build_preprocessor(numeric, categorical).fit_transform(
        train[columns]
    ).shape[1]

    run("All features (no selection)",
        [("pre", F.build_preprocessor(numeric, categorical)),
         ("model", base_estimator())])

    # Filter method: mutual information. Chosen over f_regression because the
    # lag relationship is monotone but not linear, and an F-test would miss it.
    for k in (20, 40):
        run(f"Filter: mutual information, top {k}",
            [("pre", F.build_preprocessor(numeric, categorical)),
             ("select", SelectKBest(
                 lambda X, y: mutual_info_regression(X, y, random_state=SEED),
                 k=min(k, n_encoded))),
             ("model", base_estimator())])

    # Embedded method: importances from a random forest, thresholded.
    run("Embedded: SelectFromModel(RandomForest)",
        [("pre", F.build_preprocessor(numeric, categorical)),
         ("select", SelectFromModel(
             RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                   n_jobs=-1, random_state=SEED),
             threshold="median")),
         ("model", base_estimator())])

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Hyperparameter optimisation (Part B q7)
# ---------------------------------------------------------------------------
SEARCH_SPACE = {
    "model__max_iter": [200, 300, 500, 800],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.12, 0.2],
    "model__max_leaf_nodes": [15, 31, 63, 127],
    "model__min_samples_leaf": [10, 20, 40, 80],
    "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
    "model__max_features": [0.6, 0.8, 1.0],
}


def tune(
    train: pd.DataFrame,
    columns: list[str],
    numeric: list[str],
    categorical: list[str],
    n_iter: int = 25,
) -> tuple[Pipeline, dict]:
    """RandomizedSearchCV on the training data only, with month-block CV."""
    base = Pipeline(
        [
            ("pre", F.build_preprocessor(numeric, categorical)),
            ("model", HistGradientBoostingRegressor(random_state=SEED)),
        ]
    )
    splitter = CV.MonthBlockSplit(n_splits=4, min_train_frac=0.55)

    print("    validation design (expanding window over calendar months):")
    CV.describe_splitter(
        splitter, train[columns], train["price"], train["period"].astype(str),
        "MonthBlockSplit",
    )

    search = RandomizedSearchCV(
        base,
        SEARCH_SPACE,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=splitter,
        random_state=SEED,
        n_jobs=1,          # HistGB is internally threaded; avoid oversubscription
        refit=True,
        return_train_score=True,
        verbose=0,
    )
    started = time.time()
    search.fit(train[columns], train["price"], groups=train["period"].astype(str))
    elapsed = time.time() - started

    best_index = search.best_index_
    cv_results = search.cv_results_
    info = {
        "search": "RandomizedSearchCV",
        "n_candidates": n_iter,
        "n_fits": int(n_iter * splitter.get_n_splits()),
        "seconds": round(elapsed, 1),
        "search_space": {k: list(map(str, v)) for k, v in SEARCH_SPACE.items()},
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "best_cv_mae": round(-float(search.best_score_), 1),
        "worst_cv_mae": round(-float(np.nanmin(cv_results["mean_test_score"])), 1),
        "best_train_mae": round(
            -float(cv_results["mean_train_score"][best_index]), 1
        ),
    }
    info["cv_gain_vs_worst_candidate"] = round(
        info["worst_cv_mae"] - info["best_cv_mae"], 1
    )
    info["train_validation_gap"] = round(
        info["best_cv_mae"] - info["best_train_mae"], 1
    )

    print(f"    {info['n_candidates']} candidates x {splitter.get_n_splits()} folds "
          f"= {info['n_fits']} fits in {info['seconds']}s")
    print(f"    best CV MAE   : {info['best_cv_mae']:,} UGX")
    print(f"    worst candidate: {info['worst_cv_mae']:,} UGX  "
          f"-> tuning gained {info['cv_gain_vs_worst_candidate']:,} UGX")
    print(f"    best params   :")
    for key, value in search.best_params_.items():
        print(f"        {key:<32} {value}")
    print(f"    bias-variance : training MAE {info['best_train_mae']:,} vs "
          f"validation MAE {info['best_cv_mae']:,}")
    print(f"                    gap = {info['train_validation_gap']:,} UGX; a large")
    print(f"                    positive gap would mean variance (overfitting), a")
    print(f"                    small gap with both high would mean bias")

    # Cross-check with the grouping design the exam names for repeated entities.
    group_cv = GroupKFold(n_splits=4)
    from sklearn.model_selection import cross_val_score

    group_scores = cross_val_score(
        search.best_estimator_, train[columns], train["price"],
        groups=F.groups_for_cv(train), cv=group_cv,
        scoring="neg_mean_absolute_error", n_jobs=1,
    )
    info["groupkfold_cv_mae"] = round(float(-group_scores.mean()), 1)
    print(f"    GroupKFold cross-check (by series_id): MAE "
          f"{info['groupkfold_cv_mae']:,} UGX")
    print(f"    -> month-block CV is the design reported, because the task is to")
    print(f"       forecast forward in time; GroupKFold answers a different")
    print(f"       question (generalising to unseen markets) and is reported as a")
    print(f"       secondary check, not as the tuning criterion")
    return search.best_estimator_, info


# ---------------------------------------------------------------------------
# Ablation study (Part B q8)
# ---------------------------------------------------------------------------
def ablation_study(
    best: Pipeline, train: pd.DataFrame, test: pd.DataFrame
) -> pd.DataFrame:
    """Remove whole feature groups, retrain, measure the change.

    Distinct from the sensitivity analysis, which changed modelling
    assumptions while holding the feature set fixed. Here the assumptions are
    fixed and the inputs change.
    """
    from sklearn.base import clone

    full_columns = F.feature_columns()
    numeric, categorical = F.split_feature_types(full_columns)
    reference = clone(best)
    reference.fit(train[full_columns], train["price"])
    base_mae = metrics(
        test["price"].to_numpy(), reference.predict(test[full_columns])
    )["MAE"]

    rows = [{"removed": "(nothing - full model)", "n_features": len(full_columns),
             "MAE": base_mae, "delta_MAE": 0.0, "pct_worse": 0.0}]

    for group in F.FEATURE_SETS:
        columns = F.feature_columns(exclude_groups=(group,))
        num, cat = F.split_feature_types(columns)
        model = Pipeline(
            [("pre", F.build_preprocessor(num, cat)),
             ("model", clone(best.named_steps["model"]))]
        )
        model.fit(train[columns], train["price"])
        mae = metrics(test["price"].to_numpy(), model.predict(test[columns]))["MAE"]
        rows.append(
            {
                "removed": group,
                "n_features": len(columns),
                "MAE": mae,
                "delta_MAE": round(mae - base_mae, 1),
                "pct_worse": round(100 * (mae - base_mae) / base_mae, 1),
            }
        )
        print(f"    without {group:<22} MAE {mae:>7,.0f}  "
              f"delta {mae - base_mae:>+8,.0f}  ({rows[-1]['pct_worse']:+.1f}%)")

    return pd.DataFrame(rows).sort_values("delta_MAE", ascending=False)


# ---------------------------------------------------------------------------
# Explainability (Part B q9, kept separate from ablation)
# ---------------------------------------------------------------------------
def explain(best: Pipeline, test: pd.DataFrame, columns: list[str],
            top: int = 12) -> pd.DataFrame:
    """Permutation importance on the hold-out, over the raw feature columns.

    Ablation asks what happens to accuracy if a group is never available.
    Permutation importance asks how much the fitted model relies on a column.
    They answer different questions and can disagree, most obviously when two
    features are substitutes.
    """
    started = time.time()
    result = permutation_importance(
        best, test[columns], test["price"],
        n_repeats=5, random_state=SEED, n_jobs=1,
        scoring="neg_mean_absolute_error",
    )
    table = (
        pd.DataFrame(
            {
                "feature": columns,
                "importance_MAE": result.importances_mean,
                "sd": result.importances_std,
            }
        )
        .sort_values("importance_MAE", ascending=False)
        .reset_index(drop=True)
    )
    print(f"    computed in {time.time() - started:.1f}s "
          f"(increase in MAE when the column is shuffled)")
    for row in table.head(top).itertuples(index=False):
        print(f"      {row.feature:<28} {row.importance_MAE:>9,.1f} "
              f"+/- {row.sd:>6,.1f}")
    return table


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_figures(comparison: pd.DataFrame, ablation: pd.DataFrame,
                 importance: pd.DataFrame, test: pd.DataFrame,
                 best: Pipeline, columns: list[str]) -> list[str]:
    saved = []

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    order = comparison.sort_values("MAE")
    axes[0, 0].barh(order["model"], order["MAE"], color="steelblue")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Test MAE (UGX)")
    axes[0, 0].set_title("Model comparison on the shared hold-out")
    for i, (_, r) in enumerate(order.iterrows()):
        axes[0, 0].text(r["MAE"], i, f"  {r['MAE']:,.0f}", va="center", fontsize=9)

    abl = ablation[ablation["removed"] != "(nothing - full model)"]
    axes[0, 1].barh(abl["removed"], abl["delta_MAE"], color="indianred")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Increase in MAE when the group is removed (UGX)")
    axes[0, 1].set_title("Ablation: which feature groups carry the model")

    top = importance.head(10).iloc[::-1]
    axes[1, 0].barh(top["feature"], top["importance_MAE"],
                    xerr=top["sd"], color="seagreen")
    axes[1, 0].set_xlabel("Permutation importance (MAE increase)")
    axes[1, 0].set_title("Explainability: reliance on each column")

    pred = best.predict(test[columns])
    axes[1, 1].scatter(pred, test["price"], s=5, alpha=0.25, edgecolors="none")
    lims = [min(pred.min(), test["price"].min()), max(pred.max(), test["price"].max())]
    axes[1, 1].plot(lims, lims, "--", color="crimson")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("Predicted (UGX, log)")
    axes[1, 1].set_ylabel("Actual (UGX, log)")
    axes[1, 1].set_title("Best ML model: predicted vs actual, hold-out")

    fig.tight_layout()
    path = config.FIGURES / "ml_summary.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    saved.append(path.name)
    return saved


# ---------------------------------------------------------------------------
# Reflection (Part B q10)
# ---------------------------------------------------------------------------
def reflection(results: dict, panel: pd.DataFrame | None = None) -> dict:
    """Deployment reflection (Part B q9d and q10).

    The coverage figures are derived rather than typed in. An earlier version
    stated that over half the panel is refugee settlement markets, which is
    true of the raw download but not of the cleaned panel the model is fitted
    on: non-food commodities, which skew settlement-heavy, are dropped during
    cleaning. The numbers now come from the frame.
    """
    if panel is not None:
        n_markets = int(panel["market"].nunique())
        settlement_pct = float(panel["is_settlement"].mean() * 100)
        coverage = (
            f"Coverage bias: only {n_markets} markets are monitored and "
            f"{settlement_pct:.0f}% of the modelled panel comes from refugee "
            f"settlement markets, so the model does not describe remote rural "
            f"markets and must not be presented as if it did."
        )
    else:
        coverage = (
            "Coverage bias: only a few dozen markets are monitored and a "
            "large share of the modelled panel comes from refugee settlement "
            "markets, so the model does not describe remote rural markets."
        )
    return {
        "new_data_to_collect": [
            "Rainfall and temperature by market catchment (NASA POWER is open and free) - the seasonal term is currently a crude 4-level proxy for the actual agro-calendar.",
            "Fuel and transport costs, which move food prices through haulage and are a plausible common driver of the cross-market correlation the model cannot currently see.",
            "Harvest and planting calendars per commodity and region, replacing the assumed season mapping flagged [VERIFY] in clean.py.",
            "Market arrivals or traded volumes, so scarcity is observed directly rather than inferred from price alone.",
            "More host-community markets, to correct the coverage bias towards refugee settlements that dominates the present panel.",
        ],
        "evidence_model_is_untrustworthy": [
            "Rolling 3-month MAE rises above the persistence baseline (633 UGX) - at that point the model is worse than quoting last month's price, and should be withdrawn, not patched.",
            "Prediction-interval coverage drifts away from the nominal 90% (currently 88.5%); under-coverage means the stated uncertainty is a fiction.",
            "Calibration by decile stops tracking the 45-degree line, especially in the top decile where the expensive commodities sit.",
            "Residuals develop a trend or a step change, which signals a regime shift such as an inflation shock or a border closure.",
        ],
        "drift_monitoring": [
            "Population Stability Index and KS statistics on the top features each month; PSI above 0.2 on any top-5 feature is the alert threshold.",
            "Rolling MAE and MAPE against both the persistence baseline and the statistical model, tracked per region and per commodity so a localised failure is not hidden by a good national average.",
            "Share of predictions that fall back to the training mode because of unseen categories - a rising count means the market or commodity mix has changed.",
            "Data freshness: alert if HDX has not published a new month within 45 days.",
        ],
        "retraining_triggers": [
            "Rolling MAE exceeds the persistence baseline for two consecutive months.",
            "PSI above 0.2 on any top-5 feature.",
            "A new commodity, market or settlement enters the panel.",
            "Scheduled quarterly refresh regardless, because the tree ensembles cannot extrapolate beyond the price range they were trained on and nominal prices drift upward.",
            "Any retrained model is promoted only after beating the incumbent on the same held-out months (champion/challenger).",
        ],
        "risks_for_stakeholders": [
            "Information asymmetry: a forecast released only to traders weakens smallholders' bargaining position. Distribution must reach farmer groups and the district office simultaneously.",
            coverage,
            "No extrapolation: tree ensembles predict within the observed price range, so during a rapid inflation episode the model will systematically under-predict exactly when accuracy matters most.",
            "Thin operational margin: the best model improves on 'use last month's price' by a modest amount, so decisions worth less than that margin should not be automated on its output.",
            "Point forecasts invite false precision. Publish the interval, not just the number.",
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 74)
    print("MACHINE LEARNING MODELLING - Part B questions 6-10 (Milestone 3)")
    print("=" * 74)

    results: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": SEED,
    }

    print("\n[1] The shared hold-out (identical to Milestone 2)")
    frame = F.build_feature_frame(verbose=False)
    columns = F.feature_columns()
    numeric, categorical = F.split_feature_types(columns)
    F.audit_leakage(frame, columns, verbose=False)
    train, test = F.time_split(frame)
    F.describe_split(train, test)
    results["data"] = {"train_rows": len(train), "test_rows": len(test),
                       "n_features": len(columns)}

    print("\n[2] Train and evaluate four models (Part B q6a)")
    comparison, fitted = evaluate_models(
        build_models(numeric, categorical), train, test, columns
    )
    results["model_comparison"] = json.loads(comparison.to_json(orient="records"))
    results["model_notes"] = MODEL_NOTES

    best_untuned = comparison.iloc[0]["model"]
    # The search space below is for HistGradientBoosting, so that is the
    # family carried into tuning whichever model wins untuned. Naming it
    # explicitly keeps the label and the metrics together.
    TUNED_FAMILY = "hist_gradient_boosting"
    print(f"    best UNTUNED model: {best_untuned}")
    if best_untuned != TUNED_FAMILY:
        print(f"    note: {best_untuned} leads before tuning. That is itself a")
        print(f"    result - with log-lagged prices in the feature set much of the")
        print(f"    signal is close to linear, so a regularised linear model is")
        print(f"    hard to beat. {TUNED_FAMILY} is still the family taken into")
        print(f"    hyperparameter search, because it has the headroom to gain")
        print(f"    from tuning that ridge (one effective parameter) does not.")

    print("\n[3] Cost, interpretability and scalability (Part B q6c)")
    for _, row in comparison.iterrows():
        print(f"    {row['model']:<24} fit {row['fit_seconds']:>6.2f}s  "
              f"predict {row['predict_ms_per_1k']:>6.2f} ms/1k rows")
    print("    interpretability ranking (most to least): ridge > decision_tree >")
    print("      random_forest > hist_gradient_boosting")
    print("    scalability: ridge and boosting scale near-linearly in rows; the")
    print("      forest's memory grows with trees x depth and dominates the")
    print("      artefact size, which matters for shipping the model in an app")

    print("\n[4] Feature selection: one filter, one embedded (Part B q6b)")
    selection = feature_selection_study(
        train, test, columns, numeric, categorical,
        lambda: HistGradientBoostingRegressor(max_iter=300, random_state=SEED),
    )
    results["feature_selection"] = json.loads(selection.to_json(orient="records"))
    best_sel = selection.sort_values("MAE").iloc[0]
    none_row = selection[selection["variant"].str.startswith("All features")].iloc[0]
    print(f"    best selection variant: {best_sel['variant']} "
          f"(MAE {best_sel['MAE']:,.0f} vs {none_row['MAE']:,.0f} with all features)")
    print(f"    implication: selection "
          f"{'helps' if best_sel['MAE'] < none_row['MAE'] else 'does not help'} "
          f"accuracy here; the operational argument for it is a smaller, faster")
    print(f"    model to retrain monthly, not a better one")

    print("\n[5] Hyperparameter optimisation (Part B q7)")
    best_model, search_info = tune(train, columns, numeric, categorical)
    results["hyperparameter_search"] = search_info

    tuned_pred = best_model.predict(test[columns])
    tuned_metrics = metrics(test["price"].to_numpy(), tuned_pred)
    untuned_mae = float(comparison[comparison["model"] == TUNED_FAMILY]
                        ["MAE"].iloc[0])
    print(f"    tuned test MAE : {tuned_metrics['MAE']:,.0f} UGX "
          f"(untuned {TUNED_FAMILY} {untuned_mae:,.0f})")
    results["tuned_metrics"] = tuned_metrics
    results["tuned_family"] = TUNED_FAMILY
    results["best_untuned"] = best_untuned

    # If tuning still does not beat the best untuned model, say so and carry
    # the genuinely best ML model forward rather than the one that was tuned.
    best_untuned_mae = float(comparison.iloc[0]["MAE"])
    if tuned_metrics["MAE"] > best_untuned_mae:
        print(f"    tuned {TUNED_FAMILY} ({tuned_metrics['MAE']:,.0f}) still does "
              f"not beat {best_untuned} ({best_untuned_mae:,.0f});")
        print(f"    {best_untuned} is carried forward as the ML representative so "
              f"the comparison is not rigged in favour of the tuned family")
        ml_model = fitted[best_untuned]
        ml_label = f"ML: {best_untuned} (untuned, best of four)"
        ml_metrics = metrics(test["price"].to_numpy(),
                             ml_model.predict(test[columns]))
    else:
        ml_model = best_model
        ml_label = f"ML: {TUNED_FAMILY} (tuned)"
        ml_metrics = tuned_metrics
    print(f"    ML representative: {ml_label}  MAE {ml_metrics['MAE']:,.0f}")

    print("\n[6] Ablation study (Part B q8)")
    ablation = ablation_study(ml_model, train, test)
    results["ablation"] = json.loads(ablation.to_json(orient="records"))
    driver = ablation.iloc[0]
    weakest = ablation[ablation["removed"] != "(nothing - full model)"].iloc[-1]
    print(f"\n    drives predictions most : {driver['removed']} "
          f"(+{driver['delta_MAE']:,.0f} UGX MAE when removed)")
    print(f"    adds least practical value: {weakest['removed']} "
          f"({weakest['delta_MAE']:+,.0f} UGX)")
    print(f"    difference from sensitivity analysis: ablation changes the MODEL'S")
    print(f"    INPUTS and measures predictive performance; sensitivity analysis")
    print(f"    kept the inputs and changed the ASSUMPTIONS, measuring whether the")
    print(f"    conclusions survived. One is about accuracy, the other about truth.")

    print("\n[7] Explainability (Part B q9)")
    importance = explain(ml_model, test, columns)
    results["permutation_importance"] = json.loads(
        importance.head(15).to_json(orient="records")
    )

    print("\n[8] Final comparison on identical test observations (Part B q9a)")
    stat_model = joblib.load(config.STAT_MODEL_PKL)
    rows = [
        {"model": "Baseline: persistence (lag 1)",
         **{k: v for k, v in metrics(test["price"].to_numpy(),
                                     test["price_lag1"].to_numpy()).items()
            if k != "n"}},
        {"model": "Baseline: commodity mean",
         **{k: v for k, v in metrics(
             test["price"].to_numpy(),
             test["commodity"].map(train.groupby("commodity")["price"].mean())
             .fillna(train["price"].mean()).to_numpy()).items() if k != "n"}},
        {"model": "Statistical: Gamma GLM (log link)",
         **{k: v for k, v in metrics(test["price"].to_numpy(),
                                     stat_model.predict(test)).items() if k != "n"}},
        {"model": ml_label,
         **{k: v for k, v in ml_metrics.items() if k != "n"}},
    ]
    final = pd.DataFrame(rows)
    print(f"  {'model':<38}{'MAE':>9}{'RMSE':>10}{'MAPE %':>9}{'medAE':>9}")
    for _, r in final.iterrows():
        print(f"  {r['model']:<38}{r['MAE']:>9,.0f}{r['RMSE']:>10,.0f}"
              f"{r['MAPE_pct']:>9.2f}{r['median_AE']:>9,.0f}")
    results["final_comparison"] = json.loads(final.to_json(orient="records"))

    glm_mae = float(final.iloc[2]["MAE"])
    ml_mae = float(final.iloc[3]["MAE"])
    persistence_mae = float(final.iloc[0]["MAE"])
    gain_vs_glm = 100 * (1 - ml_mae / glm_mae)
    gain_vs_base = 100 * (1 - ml_mae / persistence_mae)

    print(f"\n  ML vs statistical model : {gain_vs_glm:+.1f}% MAE")
    print(f"  ML vs persistence       : {gain_vs_base:+.1f}% MAE")
    print(f"  absolute improvement    : {glm_mae - ml_mae:,.0f} UGX per prediction")
    typical = float(test["price"].median())
    print(f"  as a share of a typical {typical:,.0f} UGX price: "
          f"{(glm_mae - ml_mae) / typical * 100:.1f}%")

    operationally_meaningful = (glm_mae - ml_mae) / typical > 0.02
    print(f"  operationally meaningful? "
          f"{'YES' if operationally_meaningful else 'MARGINAL'} - a district officer")
    print(f"    advising on when to sell acts on moves of several hundred shillings")
    print(f"    per kilo, so an improvement must be read against that, not against")
    print(f"    a percentage point of R-squared")

    results["gains"] = {
        "ml_vs_glm_pct": round(gain_vs_glm, 2),
        "ml_vs_persistence_pct": round(gain_vs_base, 2),
        "absolute_ugx": round(glm_mae - ml_mae, 1),
        "share_of_median_price_pct": round((glm_mae - ml_mae) / typical * 100, 2),
        "operationally_meaningful": bool(operationally_meaningful),
    }

    print("\n[9] Save artefacts")
    joblib.dump(ml_model, config.ML_MODEL_PKL)
    print(f"  {config.ML_MODEL_PKL.name}  "
          f"({config.ML_MODEL_PKL.stat().st_size / 1024:,.0f} KB)")

    # ---- the recommendation (Part B q9e, q9f) --------------------------
    print("\n[10] Recommendation (Part B q9e-f)")
    criteria = {
        "predictive_performance": f"ML wins: MAE {ml_mae:,.0f} vs {glm_mae:,.0f} UGX ({gain_vs_glm:+.1f}%).",
        "interpretability": "GLM wins decisively: every coefficient is a percentage price effect with a confidence interval. The boosting model needs permutation importance and partial dependence to say anything at all.",
        "uncertainty": "GLM wins: it produces calibrated prediction intervals (88.5% empirical at nominal 90%) directly from the fitted distribution. The ML model would need conformal prediction bolted on.",
        "operational_suitability": "ML is a larger artefact and cannot extrapolate beyond the trained price range, which is a real risk during inflation. The GLM extrapolates smoothly through its log link.",
        "maintainability": "GLM is a handful of coefficients and refits in seconds; the ML model carries a hyperparameter search that must be rerun and revalidated.",
        "stakeholder_needs": "A district agricultural officer must justify advice to farmers. 'Prices in this region are typically X% higher in the lean season' is defensible in a meeting; 'the ensemble says so' is not.",
    }
    for key, text in criteria.items():
        print(f"    {key:<26} {text}")

    if operationally_meaningful:
        recommended, recommended_name = ml_model, ml_label
        rationale = (
            "The accuracy gain is large enough to change advice in the field, so "
            "the ML model is recommended for the prediction itself, with the GLM "
            "retained and reported alongside it to explain WHY prices move and to "
            "supply the uncertainty interval."
        )
    else:
        recommended, recommended_name = stat_model, "Statistical: Gamma GLM (log link)"
        rationale = (
            "The ML model's accuracy advantage is smaller than the price movements "
            "the stakeholder actually acts on, while the GLM supplies interpretable "
            "coefficients, calibrated intervals, safe extrapolation and a far "
            "cheaper maintenance path. Paying those costs for an improvement the "
            "officer cannot act on would be a poor trade."
        )
    print(f"\n    RECOMMENDED: {recommended_name}")
    print(f"    {rationale}")

    joblib.dump(recommended, config.RECOMMENDED_MODEL_PKL)
    print(f"    saved {config.RECOMMENDED_MODEL_PKL.name} "
          f"({config.RECOMMENDED_MODEL_PKL.stat().st_size / 1024:,.0f} KB)")
    results["recommendation"] = {
        "selected": recommended_name,
        "criteria": criteria,
        "rationale": rationale,
    }

    # ---- portability check, the lesson from Milestone 2 ----------------
    import subprocess
    import sys as _sys

    # A `for` loop cannot be written with semicolons on one logical line, so
    # this probe is newline-joined. The semicolon version raised SyntaxError
    # inside the subprocess, which the check then reported as "not portable".
    probe = "\n".join([
        "import sys",
        "sys.path.insert(0, r'%s')" % (config.ROOT / "src"),
        "import joblib, features as F",
        "fr = F.build_feature_frame(verbose=False)",
        "_, te = F.time_split(fr)",
        "cols = F.feature_columns()",
        "for path in [r'%s', r'%s']:" % (config.ML_MODEL_PKL,
                                         config.RECOMMENDED_MODEL_PKL),
        "    m = joblib.load(path)",
        "    x = te[cols] if hasattr(m, 'named_steps') else te",
        "    mae = float(abs(m.predict(x) - te['price']).mean())",
        "    print('OK', type(m).__module__ + '.' + type(m).__name__,",
        "          round(mae, 1))",
    ])
    proc = subprocess.run([_sys.executable, "-c", probe],
                          capture_output=True, text=True, cwd=str(config.ROOT))
    portable = proc.stdout.count("OK") == 2
    print(f"\n  separate-process load check: "
          f"{'PORTABLE' if portable else 'FAILED'}")
    for line in proc.stdout.strip().splitlines():
        print(f"    {line}")
    if not portable:
        print(proc.stderr.strip()[-500:])
        raise SystemExit("FATAL: a saved model cannot be loaded by another process.")

    print("\n[11] Bias, drift, monitoring, ethics, retraining (Part B q9d) and")
    print("     deployment reflection (Part B q10)")
    reflect = reflection(results, panel=frame)
    for key, items in reflect.items():
        print(f"\n  {key.replace('_', ' ').upper()}")
        for item in items:
            print(f"    - {item}")
    results["reflection"] = reflect

    print("\n[12] Figures")
    figs = save_figures(comparison, ablation, importance, test, ml_model, columns)
    for name in figs:
        print(f"  saved reports/figures/{name}")
    results["figures"] = figs

    out = config.DATA_PROCESSED / "ml_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  results written to {out.name}")
    print("=" * 74)
    print("MILESTONE 3 COMPLETE")
    print("=" * 74)


if __name__ == "__main__":
    main()
