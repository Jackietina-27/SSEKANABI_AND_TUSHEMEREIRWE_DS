"""Cross-validation splitters that respect this dataset's structure.

sklearn's TimeSeriesSplit is not usable here, because it splits on row order.
The feature frame is sorted by (series_id, period) so that lags can be built,
which means row order runs series-by-series rather than chronologically: row 0
is 2019-02 of one series while row 100 may be 2008-05 of another. Handing that
to TimeSeriesSplit produces folds that mix eras and leak the future into the
past while looking correct.

MonthBlockSplit below splits on the calendar month instead, so each fold trains
on months strictly before the months it validates on, whatever order the rows
sit in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class MonthBlockSplit:
    """Expanding-window CV over calendar months.

    Fold k trains on the earliest months and validates on the block that
    follows, so every validation month is strictly later than every training
    month in that fold - the same relationship the final hold-out has to the
    training data.

    Pass the month values as `groups`:
        cv.split(X, y, groups=train["period"])
    """

    def __init__(self, n_splits: int = 5, min_train_frac: float = 0.5):
        self.n_splits = n_splits
        self.min_train_frac = min_train_frac

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    @staticmethod
    def _validate_months(groups) -> pd.Index:
        """Refuse groups that are not months.

        Requiring `groups` stops the row-order bug but not the next one:
        passing the series id, which is what GroupKFold wants. That mistake is
        silent - the folds then split on alphabetical ranges of series names,
        so every fold mixes all 20 years while the fold table still looks
        plausible. It happened once while building the notebooks.

        So the values must parse as months. A series id such as
        "2343|Beans|Retail" cannot, and raises here.
        """
        series = pd.Series(groups)
        try:
            months = pd.PeriodIndex(series.astype(str), freq="M")
        except Exception as exc:  # noqa: BLE001
            sample = series.astype(str).unique()[:3].tolist()
            raise ValueError(
                "MonthBlockSplit needs groups=<month values>, e.g. "
                "train['period'] or train['period'].astype(str). The values "
                f"given do not parse as months: {sample}. If these are series "
                "ids, you wanted GroupKFold, which answers a different "
                "question (generalising to unseen markets) - not this "
                "splitter, which splits forward in time."
            ) from exc
        return months

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError(
                "MonthBlockSplit needs groups=<month values>. Without them it "
                "would fall back to row order, which is exactly the bug this "
                "class exists to prevent."
            )
        months = pd.Index(self._validate_months(groups))
        unique = np.array(sorted(months.unique()))
        n_months = len(unique)

        start = int(n_months * self.min_train_frac)
        # Validation blocks of equal width over the remaining months.
        edges = np.linspace(start, n_months, self.n_splits + 1).astype(int)

        positions = np.arange(len(months))
        for i in range(self.n_splits):
            train_months = set(unique[: edges[i]])
            val_months = set(unique[edges[i]: edges[i + 1]])
            if not val_months or not train_months:
                continue
            train_mask = months.isin(train_months)
            val_mask = months.isin(val_months)
            if train_mask.sum() == 0 or val_mask.sum() == 0:
                continue
            yield positions[train_mask], positions[val_mask]


def describe_splitter(cv, X, y, groups, name: str) -> list[dict]:
    """Print and return a fold-by-fold description, for the report."""
    rows = []
    for k, (tr, va) in enumerate(cv.split(X, y, groups=groups), start=1):
        g = pd.Series(groups).to_numpy()
        rows.append(
            {
                "fold": k,
                "train_n": len(tr),
                "val_n": len(va),
                "train_months": f"{min(g[tr])} to {max(g[tr])}",
                "val_months": f"{min(g[va])} to {max(g[va])}",
            }
        )
    print(f"    {name}: {len(rows)} folds")
    for r in rows:
        print(f"      fold {r['fold']}  train {r['train_n']:>6,} "
              f"[{r['train_months']}]   val {r['val_n']:>5,} [{r['val_months']}]")
    return rows
