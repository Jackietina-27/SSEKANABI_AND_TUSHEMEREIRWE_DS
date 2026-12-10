# Contribution Record


## Members

| Code | Name | Access number | GitHub account |
|---|---|---|---|
| **A** | `<TUSHEMEREIRWE CATHERINE>` | `B40821` | `<github-handle>` |
| **B** | `<SSEKANABI JACQUELINE TINA>` | `B38641` | `<github-handle>` |

**TODO:** replace the placeholders above, and set `ACCESS` in
[src/config.py](src/config.py) to match.

> **This directory is not a git repository yet.** The exam asks each student to
> prove their contribution, and the strongest evidence it names - separate
> GitHub accounts, an independent `git log`, a contributors graph - does not
> exist until the repository does. Do this before the next working session,
> not at the end: `git init`, commit the current state, then have each member
> commit their own subsequent work from their own account. Commit hashes
> cannot be back-filled into the tables below.

## How contribution is evidenced

1. **Separate GitHub accounts.** Each member commits their own work from their
   own account so `git log` and the GitHub contributors graph are independent
   corroboration of this table.
2. **Genuine pair work is co-authored**, not attributed to whoever was typing:
   ```
   Co-Authored-By: Name 2 <email@example.com>
   ```
3. **Notebook sections are signed.** Each major section opens with a markdown
   line such as `*Author: B38641*`.
4. **This table links commit hashes.** Fill in the hash once the work is pushed;
   a reviewer can then verify any single row in isolation.

---

## Milestone 1 — Part A: framing, acquisition, cleaning, exploration (20 marks)

| Task | Owner | Reviewer | Commits | Status |
|---|---|---|---|---|
| Repository, environment, `config.py` | | | | built |
| `collect_prices.py` (HDX, reproducible) | | | | built; 35,210 x 16 asserted |
| `collect_text.py` (World Bank + Europe PMC) | | | | built; 834 docs, ReliefWeb ruled out on evidence |
| Corpus relevance audit (`nlp.relevance_audit`) | | | | built; 49.8% name Uganda, 34 dropped, 800 retained |
| Problem statement, stakeholder, SDG / NDP alignment | | | | drafted; **two `[VERIFY]` citations outstanding** |
| Hypotheses, dependent and independent variables | | | | built; H1-H3 stated before modelling |
| Licensing, privacy risk and minimisation write-up | | | | built; CC BY-IGO, minimisation at collection |
| Cleaning, validity checks, failed-merge check | | | | built; nine ordered stages, 287 -> 156 outliers |
| Feature engineering and encoding/scaling design | | | | built; 23 features in five groups, calendar lags |
| EDA: distributions, Q-Q, normality | | | | built; skew 4.28 -> 0.56, Shapiro 0.551 -> 0.975 |
| EDA: relationships and anomalies | | | | built; three figures |
| Hypothesis tests H1-H3, row and series level | | | | built; all three rejected, H1 survives aggregation |
| Effect sizes (region 1.6%, season 0.3%) | | | | built; significance separated from importance |
| Parametric vs non-parametric disagreement | | | | built; scanned 5,407 comparisons, 6.4% disagree among market pairs |
| Five stakeholder insights | | | | built in `eda.py` |

## Milestone 2 — Part B: statistical modelling (20 marks)

| Task | Owner | Reviewer | Commits | Status |
|---|---|---|---|---|
| Baseline models (persistence, commodity mean) | | | | built; 633 and 907 UGX MAE |
| Gamma GLM specification and family justification | | | | built; four properties of the outcome, variance/mean 4,514 |
| `region × season` interaction and fit comparison | | | | built; LR, cluster-robust Wald and AIC all support it |
| Coefficient interpretation for the stakeholder | | | | built; `exp(b) - 1` as a percentage price effect |
| Explanatory vs predictive specification | | | | built; lags excluded from the explanatory fit |
| Comparison against the Part A hypothesis tests | | | | built |
| Diagnostics: residuals, dispersion, Cook's distance | | | | built; phi 0.0316, deviance/df 0.0279 (expected for Gamma) |
| Multicollinearity (VIF) | | | | built |
| Dependence structure and cluster-robust SEs | | | | built; 33.4% of series ACF(1) > 0.2, SE inflation 3.28x |
| Leakage register and validation design | | | | built; random split 358 vs time split 616 UGX |
| `MonthBlockSplit`, and why not `TimeSeriesSplit` | | | | built in `cv.py`; refuses non-month groups |
| Sensitivity analysis table | | | | built; eight variants, sample scope most consequential |
| Uncertainty: CIs, prediction intervals, block bootstrap | | | | built; 88.5% coverage at nominal 90%, elasticity 0.5255 (SE 0.0352) |
| Test-set evaluation, strengths and limitations | | | | built; 587 UGX on the shared hold-out |
| `<ACCESS>_Stat_model.pkl` | | | | built; verified loadable in a separate process |

## Milestone 3 — Part B: machine learning and comparison (20 marks)

| Task | Owner | Reviewer | Commits | Status |
|---|---|---|---|---|
| Ridge / ElasticNet | | | | built; best untuned model at 586 UGX |
| Decision tree | | | | built |
| Random forest (ensemble) | | | | built |
| Histogram gradient boosting (ensemble) | | | | built |
| Filter feature selection (mutual information) | | | | built |
| Embedded feature selection (`SelectFromModel`) | | | | built; RFE rejected on cost, with the reason recorded |
| Cost, interpretability and scalability discussion | | | | built |
| Hyperparameter search and validation strategy | | | | built; 100 fits, CV 626.8 -> 393.8 UGX |
| **The tuned model did not win** and was not promoted | | | | built; 595.1 vs 586 on the hold-out |
| `<ACCESS>_ML_model.pkl` | | | | built; verified loadable in a separate process |
| Ablation study (by engineered group) | | | | built; lags +328 UGX, geography -6.9 UGX |
| Explainability (permutation importance) | | | | built; impurity importances rejected as biased |
| Baseline vs statistical vs ML comparison table | | | | built; identical row index asserted |
| Bias, drift, monitoring, ethics, retraining triggers | | | | built; coverage bias derived, not asserted (39%) |
| Final recommendation and `<ACCESS>_recommended_model.pkl` | | | | built; **the GLM, not the lowest error** |
| Deployment reflection (five sub-questions) | | | | built |

## Milestone 4 — Part C: NLP and decision support (20 marks)

| Task | Owner | Reviewer | Commits | Status |
|---|---|---|---|---|
| Text preprocessing with negations retained | | | | built; 13 negations subtracted from the stop-word list |
| Lemmatisation vs stemming justification | | | | built; WordNet, with the generic `-ing` rule removed |
| TF-IDF representation and parameter choices | | | | built; 797 x 4,160, with document-frequency evidence against Bag of Words |
| K-means themes, K justification, visualisation | | | | built; k = 10, **silhouette ~0.01 reported plainly** |
| Direct integration into the Part B model | | | | built; paired 8-seed study, sign test p = 1.00, **no effect demonstrated** |
| Indirect integration (themes contextualising findings) | | | | built; commodity join key chosen on measured coverage |
| Streamlit app: inputs, prediction, recommendation panel | | | | built; smoke-tested with `AppTest`, no exceptions |
| App: forecast vs seasonal what-if, measured accuracy | | | | built; quotes its own hold-out MAE, not an adjective |
| Stakeholder recommendations | | | | built |
| Monitoring plan | | | | built; six signals with thresholds and actions |

## Milestone 5 — Part C: report, presentation, defence (20 marks)

| Task | Owner | Reviewer | Commits | Status |
|---|---|---|---|---|
| Report: problem, CRISP-DM, data workflow | | | | drafted in `reports/REPORT_DRAFT.md` |
| Report: models and results | | | | drafted; every number read from the pipeline's JSON |
| Report: ethics, limitations, conclusion | | | | drafted |
| IEEE reference list | | | | drafted; 16 references, **two marked `[VERIFY]`** |
| Formatting into Trebuchet MS 12 pt / 1.5 / justified PDF | | | | **outstanding** - the draft estimates 12.0 pages |
| Slides 1-8 (A12345 as the outline splits them) | | | | outlined in `reports/SLIDES_OUTLINE.md` |
| Slides 9-15 (A12346) | | | | outlined |
| Ten rehearsed defence questions | | | | drafted |
| README, requirements, repository documentation | | | | built and current |
| Clean-kernel re-run of all four notebooks | | | | done; `make_notebooks.py --force --execute`, zero error cells |
| Replace `ACCESS` with the real access numbers and re-run | | | | **outstanding** |
| Submission zip | | | | **outstanding** |

---

## Presentation split (15 individually-awarded marks)

Both members must present and answer questions equally. Agree the split early
and rehearse it twice.

`reports/SLIDES_OUTLINE.md` proposes the split below. It is deliberately not
a split by lifecycle stage: each member covers framing, method, result and
limitation, so neither can be examined on only one part of the project.

| Segment | Slides | Presenter | Minutes |
|---|---|---|---|
| Problem, stakeholder, SDG / NDP, hypotheses | 1-3 | B40821 | 2:00 |
| Data, licensing, privacy, cleaning, EDA | 4-6 | B40821 | 2:15 |
| Hypothesis tests, effect sizes, test families | 7-8 | B40821 | 1:30 |
| Statistical model and interpretation | 9 | B38641 | 0:45 |
| Leakage and validation design | 10 | B38641 | 0:45 |
| Dependence and uncertainty | 11 | B38641 | 0:45 |
| ML comparison, tuning, ablation | 12 | B38641 | 0:45 |
| Table I and the recommendation | 13 | B38641 | 0:50 |
| Text analytics and the honest negative | 14 | B38641 | 0:45 |
| App demo, monitoring, ethics | 15 | B38641 | 1:00 |


- Why Gamma GLM rather than OLS on raw price - or on log price?
- Why would a random train/test split be wrong for this dataset, and what did
  you measure it to be worth? (358 vs 616 UGX: 42% flattery.)
- What is the difference between your ablation study and your sensitivity
  analysis? And between feature importance and explainability?
- What does your interaction term mean in plain words?
- Your effect sizes are 1.6% and 0.3%. Is the finding real, and does it matter?
- Is your accuracy improvement operationally meaningful for a district officer?
  (1.3 UGX between the two families; 7.2% over persistence.)
- Your silhouette scores are 0.01. Why cluster at all?
- Did the text analytics help? (No - and explain the paired seed design that
  showed it.)
- About half your corpus does not mention Uganda. Does that undermine Part C?
- What would convince you the deployed model is no longer trustworthy?

`reports/SLIDES_OUTLINE.md` carries a written answer to each of these; rehearse
from there, out loud, twice.
