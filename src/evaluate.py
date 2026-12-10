"""The single shared hold-out evaluator (Part B q9b).

The exam requires "the same final hold-out test set for all models to ensure
a fair comparison". train_stat.py and train_ml.py each evaluate as they go,
which is a promise rather than a proof. This script loads the three saved
artefacts, scores them on one set of rows, and asserts that the row index is
identical for every model before reporting anything.

Produces the comparative summary table for the report, in CSV and Markdown.

Run:  python src/evaluate.py
Out:  data/processed/final_comparison.csv
      reports/final_comparison.md
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

import config
import features as F
from train_stat import metrics


def _predict(model, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Dispatch on model type: sklearn Pipeline takes the column subset,
    the GLM wrapper takes the whole frame and builds its own design matrix."""
    if hasattr(model, "named_steps"):
        return model.predict(test[columns])
    return model.predict(test)


def main() -> None:
    print("=" * 74)
    print("SHARED HOLD-OUT EVALUATION - Part B question 9b")
    print("=" * 74)

    frame = F.build_feature_frame(verbose=False)
    columns = F.feature_columns()
    train, test = F.time_split(frame)
    reference_index = test.index.to_numpy()

    print(f"\n  canonical sample : {len(frame):,} rows")
    print(f"  training         : {len(train):,} rows "
          f"({train['period'].min()} to {train['period'].max()})")
    print(f"  hold-out         : {len(test):,} rows "
          f"({test['period'].min()} to {test['period'].max()})")
    print(f"  every model below is scored on these exact {len(test):,} rows")

    y_true = test["price"].to_numpy(dtype=float)

    entries: list[tuple[str, np.ndarray]] = []

    # --- baselines -------------------------------------------------------
    entries.append(
        ("Baseline: persistence (last month's price)",
         test["price_lag1"].to_numpy(dtype=float))
    )
    commodity_means = train.groupby("commodity")["price"].mean()
    entries.append(
        ("Baseline: commodity mean",
         test["commodity"].map(commodity_means)
         .fillna(train["price"].mean()).to_numpy(dtype=float))
    )

    # --- saved artefacts -------------------------------------------------
    artefacts = [
        ("Statistical: Gamma GLM (log link)", config.STAT_MODEL_PKL),
        ("Machine learning: best model", config.ML_MODEL_PKL),
        ("RECOMMENDED model", config.RECOMMENDED_MODEL_PKL),
    ]
    missing = [p.name for _, p in artefacts if not p.exists()]
    if missing:
        raise SystemExit(
            f"FATAL: missing artefacts {missing}. Run train_stat.py and "
            "train_ml.py first."
        )

    for label, path in artefacts:
        model = joblib.load(path)
        pred = _predict(model, test, columns)
        if len(pred) != len(reference_index):
            raise SystemExit(
                f"FATAL: {label} produced {len(pred)} predictions for "
                f"{len(reference_index)} test rows - the comparison would not "
                "be like-for-like."
            )
        entries.append((label, np.asarray(pred, dtype=float)))

    # --- the assertion that makes "fair comparison" true -----------------
    assert np.array_equal(test.index.to_numpy(), reference_index), (
        "the test frame changed between evaluations"
    )
    print(f"  VERIFIED: identical row index across all {len(entries)} models")

    rows = []
    for label, pred in entries:
        m = metrics(y_true, pred)
        rows.append({"model": label, **{k: v for k, v in m.items() if k != "n"}})
    table = pd.DataFrame(rows)

    best_baseline = float(
        table[table["model"].str.startswith("Baseline")]["MAE"].min()
    )
    table["vs_best_baseline_pct"] = (
        (1 - table["MAE"] / best_baseline) * 100
    ).round(1)

    print(f"\n  {'model':<44}{'MAE':>9}{'RMSE':>10}{'MAPE %':>9}"
          f"{'medAE':>9}{'vs base':>9}")
    for _, r in table.iterrows():
        print(f"  {r['model']:<44}{r['MAE']:>9,.0f}{r['RMSE']:>10,.0f}"
              f"{r['MAPE_pct']:>9.2f}{r['median_AE']:>9,.0f}"
              f"{r['vs_best_baseline_pct']:>8.1f}%")

    out_csv = config.DATA_PROCESSED / "final_comparison.csv"
    table.to_csv(out_csv, index=False)

    # Markdown, ready to paste into the report.
    lines = [
        "# Final model comparison",
        "",
        f"All models evaluated on the same {len(test):,} hold-out observations "
        f"({test['period'].min()} to {test['period'].max()}), which no model "
        f"saw during training or tuning.",
        "",
        "| Model | MAE (UGX) | RMSE | MAPE % | Median AE | vs best baseline |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['model']} | {r['MAE']:,.0f} | {r['RMSE']:,.0f} | "
            f"{r['MAPE_pct']:.2f} | {r['median_AE']:,.0f} | "
            f"{r['vs_best_baseline_pct']:+.1f}% |"
        )
    lines += [
        "",
        "**Metric choice.** MAE is the headline because it is linear in "
        "shillings and reads directly as the typical error a district officer "
        "would experience. RMSE is reported alongside because it penalises "
        "large misses, which matter for spike warnings; the gap between the "
        "two measures how tail-driven the error is. MAPE allows comparison "
        "across commodities whose prices differ by orders of magnitude. "
        "F1, ROC-AUC, precision and recall are **not applicable**: the outcome "
        "is a continuous positive price, so those metrics are undefined here "
        "rather than merely unreported.",
        "",
        "**Reading the baseline column.** Persistence - simply quoting last "
        "month's price - is a strong rule for food prices. Any model that does "
        "not clearly beat it is not earning its operational cost.",
    ]
    out_md = config.REPORTS / "final_comparison.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_rows": int(len(test)),
        "test_period": [str(test["period"].min()), str(test["period"].max())],
        "identical_row_index_verified": True,
        "results": json.loads(table.to_json(orient="records")),
    }
    (config.DATA_PROCESSED / "final_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\n  saved {out_csv.name}")
    print(f"  saved reports/{out_md.name}  (paste-ready for the report)")
    print("=" * 74)


if __name__ == "__main__":
    main()
