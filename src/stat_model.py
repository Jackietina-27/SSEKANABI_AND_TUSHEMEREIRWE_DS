"""The fitted Gamma GLM wrapper, kept out of train_stat.py on purpose.

Pickle stores a class by import path, not by value. A class defined in a script
that is executed directly is recorded as `__main__.GammaGLMModel`, so the saved
model only unpickles in another process where that same class is `__main__` -
never true for the Streamlit app, a notebook or `evaluate.py`. They all fail
with:

    AttributeError: Can't get attribute 'GammaGLMModel' on <module '__main__'>

The training script's own reload check cannot catch it either, because it runs
in the one process where the class is `__main__`, so the bug stays invisible
until Part C.

Defining the class here makes the pickle record `stat_model.GammaGLMModel`,
which resolves in any process with `src/` on sys.path. Nothing heavy is
imported at module level, so loading a saved model does not drag in the
training code.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

CLUSTER_COL = "series_id"
CATEGORICAL_IN_FORMULA = ["commodity", "region", "season", "pricetype"]


class GammaGLMModel:
    """A fitted Gamma GLM (log link) that can predict and give intervals.

    Saved as the required `<ACCESS>_Stat_model.pkl`.

    It stores plain arrays because patsy's DesignInfo raises
    NotImplementedError on pickling, and a statsmodels results object holds a
    reference to it through `model.data.design_info`. Keeping either as an
    attribute makes the whole model unpicklable, so the required artefact
    could not be saved at all.

    `fit()` therefore extracts what prediction needs into numpy arrays and
    Python lists - coefficients, covariance, column names, dispersion,
    category levels - and `__getstate__` drops the live statsmodels object.
    The design matrix is rebuilt at predict time from the stored formula and
    category levels, then reindexed onto the stored column names so alignment
    cannot drift.
    """

    def __init__(self, formula: str, name: str = "gamma_glm"):
        self.formula = formula
        self.rhs = formula.split("~", 1)[1].strip()
        self.name = name
        self.results = None          # transient: diagnostics only, not pickled
        self.dispersion = None
        self.column_names: list[str] = []
        self.params_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None
        self.category_levels: dict[str, list] = {}
        self.category_mode: dict[str, object] = {}
        self.fitted_at = None
        self.n_train = None
        self.last_unseen: dict[str, int] = {}

    # -- fitting ---------------------------------------------------------
    def fit(self, train: pd.DataFrame, cluster: bool = True) -> "GammaGLMModel":
        # Fix category levels before building the design matrix, so training
        # and prediction encode identically.
        for col in CATEGORICAL_IN_FORMULA:
            if col in train.columns:
                self.category_levels[col] = sorted(
                    train[col].dropna().unique().tolist()
                )
                self.category_mode[col] = train[col].mode().iat[0]
        train = self._align(train)

        y, X = patsy.dmatrices(self.formula, train, return_type="dataframe")

        model = sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log()))
        if cluster:
            self.results = model.fit(
                cov_type="cluster",
                cov_kwds={"groups": train[CLUSTER_COL].to_numpy()},
            )
        else:
            self.results = model.fit()

        # Everything below is picklable and is all `predict` needs.
        self.column_names = list(X.columns)
        self.params_ = np.asarray(self.results.params, dtype=float)
        self.cov_ = np.asarray(self.results.cov_params(), dtype=float)
        # Gamma dispersion: Pearson chi-square over residual degrees of
        # freedom. Needed for prediction intervals.
        self.dispersion = float(self.results.pearson_chi2 / self.results.df_resid)
        self.fitted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.n_train = int(len(train))
        return self

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["results"] = None  # holds patsy DesignInfo; not picklable
        return state

    # -- prediction ------------------------------------------------------
    def _align(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Pin categorical levels to those seen in training.

        Unseen levels are mapped onto the training mode, which keeps the
        Streamlit app working when a user picks a combination the model never
        saw. Replacements are counted in `last_unseen` so they are never
        silent.
        """
        frame = frame.copy()
        self.last_unseen = {}
        for col, levels in self.category_levels.items():
            if col not in frame.columns:
                continue
            unseen = ~frame[col].isin(levels)
            if unseen.any():
                self.last_unseen[col] = int(unseen.sum())
                frame.loc[unseen, col] = self.category_mode[col]
            # Fixed categories => identical dummy columns and reference level.
            frame[col] = pd.Categorical(frame[col], categories=levels)
        return frame

    def design_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        frame = self._align(frame)
        X = patsy.dmatrix(self.rhs, frame, return_type="dataframe")
        if self.column_names:
            missing = [c for c in self.column_names if c not in X.columns]
            extra = [c for c in X.columns if c not in self.column_names]
            if missing or extra:
                # Reindex is the safety net, not the mechanism: fixed
                # categories should already guarantee alignment.
                X = X.reindex(columns=self.column_names, fill_value=0.0)
            else:
                X = X[self.column_names]
        return np.asarray(X, dtype=float)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Mean price prediction. Log link, so mu = exp(X beta)."""
        if self.params_ is None:
            raise RuntimeError("Model is not fitted.")
        return np.exp(self.design_matrix(frame) @ self.params_)

    def predict_interval(
        self,
        frame: pd.DataFrame,
        level: float = 0.90,
        n_sims: int = 400,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulation-based prediction interval for a Gamma GLM.

        Propagates both sources of uncertainty, where a naive interval carries
        only the first:
          1. parameter uncertainty - draw beta from its (cluster-robust)
             asymptotic normal distribution;
          2. observation noise - draw y from Gamma(shape=1/phi, scale=mu*phi).

        Returns (mean, lower, upper).
        """
        import config

        rng = np.random.default_rng(
            config.RANDOM_SEED if seed is None else seed
        )
        X = self.design_matrix(frame)
        beta_draws = rng.multivariate_normal(
            self.params_, self.cov_, size=n_sims, method="eigh"
        )  # (B, p); eigh tolerates the near-singular robust covariance
        mu_draws = np.exp(X @ beta_draws.T)                            # (n, B)

        shape = 1.0 / self.dispersion
        y_draws = rng.gamma(shape=shape, scale=mu_draws * self.dispersion)

        alpha = (1.0 - level) / 2.0
        lower = np.quantile(y_draws, alpha, axis=1)
        upper = np.quantile(y_draws, 1.0 - alpha, axis=1)
        return np.exp(X @ self.params_), lower, upper


def prune_constant_terms(formula: str, frame: pd.DataFrame) -> tuple[str, list[str]]:
    """Drop formula terms whose source columns are constant in `frame`.

    Needed by the sensitivity analysis. Filtering to host-community markets
    makes `settlement` all-zero, so its column becomes zero-variance, the
    design matrix is rank-deficient by exactly one, and the fit raises
    LinAlgError. Rather than hard-coding that case, any term whose underlying
    columns no longer vary is removed and reported.
    """
    import re

    lhs, rhs = formula.split("~", 1)
    terms = [t.strip() for t in rhs.split("+")]
    kept, dropped = [], []
    for term in terms:
        names = re.findall(r"[A-Za-z_][A-Za-z_0-9]*", term)
        data_cols = [n for n in names if n in frame.columns]
        if data_cols and all(frame[c].nunique(dropna=True) <= 1 for c in data_cols):
            dropped.append(term)
        else:
            kept.append(term)
    return f"{lhs.strip()} ~ " + " + ".join(kept), dropped
