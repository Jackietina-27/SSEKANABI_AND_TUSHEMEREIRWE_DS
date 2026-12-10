# Predicting Staple Food Prices in Uganda's Monitored Markets

**DSC8203 — Data Science Lifecycle | MSc Data Science, Year 1 Semester 1**
Uganda Christian University, Faculty of Engineering, Design and Technology
Advent 2026 Semester — 100% project-based examination

| | |
|---|---|
| **Group members** | `<TUSHEMEREIRWE CATHERINE>` (`B40821`), `<SSEKANABI JACQUELINE TINA>` (`B38641`) — **TODO: replace** |
| **Repository** | `<GitHub URL>` — **TODO: add** |
| **Stakeholder** | District Agricultural Officer, Gulu District Local Government |
| **SDG alignment** | SDG 2 (Zero Hunger), target 2.c — proper functioning of food commodity markets and timely access to market information |
| **NDP alignment** | Uganda NDP IV (FY2025/26–2029/30), agro-industrialisation / market access — *verify exact programme wording against the official NPA document* |

---

## 1. Project description

Monthly staple-food prices vary sharply across Uganda's monitored markets and
seasons, and district agricultural officers typically receive price information
too late to advise farmers on when and where to sell. This project applies the
full data science lifecycle (CRISP-DM) to that problem:

- **Part A** — frames the problem, collects a 20-year market price panel and a
  corpus of food-security documents, cleans both, and explores them.
- **Part B** — fits a Gamma GLM (log link) as the statistical model and compares
  it against a persistence baseline and four machine learning models on one
  shared hold-out test set.
- **Part C** — mines the text corpus for themes, links those themes back to the
  price model, and delivers a Streamlit decision-support prototype plus
  stakeholder recommendations.

**Outcome variable:** `price` (UGX per unit) — continuous and strictly positive.
**Model family justification:** on the cleaned panel price is strictly
positive with raw skewness **4.28** (0.56 after log transformation), excess
kurtosis 24.6, and **zero** non-positive values, and its variance rises with
its mean (variance/mean ≈ **4,514**) — the case for a Gamma GLM with a log
link. Poisson and negative binomial are inapplicable because the outcome is
not a count; OLS on raw price is heteroscedastic and can predict negative
prices; and OLS on log price models the mean of the log, which back-transforms
to a median where the stakeholder needs a mean.

---

## 2. Software environment

| | |
|---|---|
| Python | **3.13.7** |
| OS developed on | Windows 11 Pro (10.0.26300) |
| Dependency file | [requirements.txt](requirements.txt) (pinned) |

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

Key pinned versions: pandas 3.0.2, numpy 2.4.4, scikit-learn 1.9.1,
statsmodels 0.15.0, scipy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2,
streamlit 1.67.0, requests 2.34.2, joblib 1.6.0, nltk 3.9.1.

## 3. Random seeds

A single seed is defined in [src/config.py](src/config.py) as
`RANDOM_SEED = 42` and is passed to every train/test split, cross-validation
splitter, hyperparameter search and model constructor. No other seed is set
anywhere in the project, so a fresh clone reproduces the reported numbers.

---

## 4. Data sources and collection dates

### 4.1 Structured dataset — market food prices

| | |
|---|---|
| **Publisher** | WFP Vulnerability Analysis and Mapping (VAM) |
| **Dataset** | *Uganda — Food Prices* |
| **Access route** | Humanitarian Data Exchange (HDX) CKAN API → signed download |
| **API** | `https://data.humdata.org/api/3/action/package_show?id=wfp-food-prices-for-uganda` |
| **Licence** | **CC BY-IGO** — reuse permitted with attribution |
| **Collected** | **2026-12-06** (see `data/raw/provenance.json` for the exact UTC timestamp and SHA-256) |
| **Volume** | **35,210 observations × 16 variables**, 2006-01-15 → 2026-10-15 |
| **Coverage** | 43 markets, 37 districts, 38 commodities, 8 categories; strictly monthly (every observation dated the 15th) |

**Required attribution:** World Food Programme Vulnerability Analysis and
Mapping (WFP VAM), *"Uganda – Food Prices"*, via the Humanitarian Data Exchange
(HDX). Licensed CC BY-IGO.

### 4.2 Text corpus — food security documents

| | |
|---|---|
| **Sources** | World Bank Documents & Reports; Europe PMC |
| **APIs** | `https://search.worldbank.org/api/v3/wds`, `https://www.ebi.ac.uk/europepmc/webservices/rest/search` |
| **Keys required** | **None** — both are open endpoints |
| **Collected** | **2026-12-06** |
| **Volume collected** | **834 documents** (exam minimum: 300), median ~1,690 characters each; 727 dated within 2006–2026 |
| **Volume after audit** | **800 documents** retained, of which 797 clear the 20-token floor for clustering |

**Not used:** the ReliefWeb API — v1 is decommissioned (HTTP 410) and v2
returns HTTP 403 without a pre-approved `appname`.

**Relevance audit — the corpus is less Ugandan than the query implied.** The
Europe PMC query was `(Uganda) AND ("food security" OR …)`, but Europe PMC
matches on the whole record — subject headings, affiliations, reference lists —
while only the abstract is stored. A document can therefore satisfy a Uganda
query without the stored text naming Uganda. `nlp.relevance_audit()` measures
this instead of assuming it:

| | |
|---|---|
| Name Uganda in the stored text | **415 of 834 (49.8%)** |
| …in the World Bank subset | 94.3% |
| …in the Europe PMC subset | 31.0% |
| Topically about food or agriculture | 683 |
| Dropped — neither Uganda nor food | **34** |
| Retained | **800** |

A document is kept if it names Uganda **or** is topically about food and
agriculture, because regional comparators are genuinely useful for themes. The
corpus is therefore described as *documents on food prices, markets and food
security, about half of them explicitly about Uganda* — not as 834 documents
about Uganda, which it is not. The exam's floor of 300 is met by the
Uganda-only subset alone, so the filter costs nothing in compliance.

### 4.3 Link between the two datasets

The defensible join key is **commodity**, measured rather than assumed: 35% of
collected documents name a commodity present in the price panel (maize, rice,
beans, millet, cassava, sorghum), against only 7% naming a panel district.
Document dates are usable but unevenly distributed across years, so a monthly
text feature would be mostly missing. Part C therefore builds
**commodity-level** text features and states the collinearity caveat openly —
such features are constant within commodity and so compete with commodity
fixed effects.

---

## 5. Repository structure

```
├── PLAN.md                     # full implementation plan and rubric mapping
├── README.md
├── requirements.txt
├── CONTRIBUTIONS.md            # per-milestone contribution evidence
├── src/
│   ├── config.py               # ACCESS numbers, paths, RANDOM_SEED
│   ├── http_utils.py           # retry-with-backoff HTTP helpers
│   ├── collect_prices.py       # HDX → data/raw/<ACCESS>_raw.csv
│   ├── collect_text.py         # World Bank + Europe PMC → <ACCESS>_text.csv
│   ├── clean.py                # nine ordered stages → <ACCESS>_clean.csv
│   ├── features.py             # leakage-safe, calendar-aware feature builders
│   ├── cv.py                   # MonthBlockSplit; refuses non-month groups
│   ├── eda.py                  # EDA, H1–H3, the test-family disagreement
│   ├── stat_model.py           # GammaGLMModel (its own module, so it pickles)
│   ├── train_stat.py           # Gamma GLM → <ACCESS>_Stat_model.pkl
│   ├── train_ml.py             # 4 models, tuning, ablation → <ACCESS>_ML_model.pkl
│   ├── nlp.py                  # corpus audit, TF-IDF, themes, integration test
│   ├── evaluate.py             # the single shared hold-out evaluator
│   ├── make_notebooks.py       # generates and executes all four notebooks
│   └── make_report.py          # REPORT_DRAFT.md and SLIDES_OUTLINE.md
├── notebooks/
│   ├── 01_PartA_framing_data_eda.ipynb
│   ├── 02_PartB_statistical_modelling.ipynb
│   ├── 03_PartB_machine_learning.ipynb
│   └── 04_PartC_nlp_integration.ipynb
├── data/{raw,processed}/
├── models/                     # the three required .pkl files
├── app/app.py                  # Streamlit decision-support prototype
└── reports/
    ├── REPORT_DRAFT.md         # generated; every number read from the JSON
    ├── SLIDES_OUTLINE.md       # generated; 15 slides split between members
    └── figures/                # seven figures; two go in the report
```

Logic lives in `src/`; the notebooks import it, execute it, and carry the
justification markdown that the exam requires after every output.

---

## 6. How to reproduce

Run from the repository root, in order:

```bash
# 1. Collect both datasets (each asserts the exam's volume thresholds and
#    exits non-zero if they are not met)
python src/collect_prices.py          # → data/raw/<ACCESS>_raw.csv
python src/collect_text.py            # → data/raw/<ACCESS>_text.csv

# 2. Clean (nine ordered stages, with a failed-merge check)
python src/clean.py                   # → data/processed/<ACCESS>_clean.csv

# 3. Milestone 1 question 4: EDA, hypothesis tests, the test-family
#    disagreement scan, five stakeholder insights
python src/eda.py                     # → eda_results.json, 3 figures

# 4. Milestone 2: Gamma GLM, diagnostics, dependence, sensitivity, intervals
python src/train_stat.py              # → <ACCESS>_Stat_model.pkl

# 5. Milestone 3: four models, feature selection, tuning, ablation,
#    permutation importance, deployment reflection
python src/train_ml.py                # → <ACCESS>_ML_model.pkl, recommended

# 6. Milestone 4 questions 1–3: corpus audit, TF-IDF, K-means themes,
#    the paired-seed integration test
python src/nlp.py                     # → nlp_results.json, text features

# 7. The one shared hold-out comparison (asserts an identical row index
#    across all five models before reporting anything)
python src/evaluate.py                # → final_comparison.csv

# 8. Generate and execute all four notebooks, then compose the report and
#    the slide outline from the saved results
python src/make_notebooks.py --execute
python src/make_report.py             # → reports/REPORT_DRAFT.md, SLIDES_OUTLINE.md

# 9. Typeset the artefacts that are actually submitted: the PDF in
#    Trebuchet MS 12pt / 1.5 spacing / justified, and the editable deck.
#    The page count is MEASURED from the built PDF, not estimated, and the
#    build refuses to finish outside the 8-12 page range or above 15 slides.
python src/make_pdf.py                # → <ACCESS>_report.pdf, <ACCESS>_slides.pptx

# 10. Re-run step 8 once more so the draft's page-budget section carries the
#     measured page count rather than the word-count estimate
python src/make_report.py

# 11. The decision-support prototype
streamlit run app/app.py

# 12. Package the submission. This refuses to build if the access numbers are
#     still the placeholders, if a [VERIFY] citation is unresolved, or if any
#     notebook carries a cell with no output or a traceback.
python src/make_submission.py --dry-run   # inspect the file list first
python src/make_submission.py             # → <ACCESS>_MSDS1_Data Science Lifecycle.zip
```

Every module writes a `*_run.log` and a `*_results.json` beside its outputs,
and `make_report.py` reads only those JSON files — so the report cannot drift
from the code. Re-run `make_report.py` after re-running any milestone.

`make_notebooks.py` will not overwrite a notebook that already carries
executed output unless `--force` is given, so hand-worked notebooks are safe;
`--only 03` restricts it to one notebook. Before submitting, run
`python src/make_notebooks.py --force --execute` from a fresh clone —
notebooks that execute only in the session that wrote them are the most common
cause of lost reproducibility marks.

---

## 7. Results as built

All five models are scored on the **same 2,260 hold-out observations**
(2025-11 → 2026-10), never seen in training; `evaluate.py` asserts the row
index is identical across models before it reports anything.

| Model | MAE (UGX) | RMSE | MAPE | Median AE |
|---|---:|---:|---:|---:|
| Baseline: persistence (last month's price) | 633 | 2,043 | 13.8% | 162 |
| Baseline: commodity mean | 907 | 2,130 | 21.5% | 394 |
| Statistical: Gamma GLM (log link) | **587** | 1,770 | 13.3% | 178 |
| Machine learning: best model | 586 | 1,696 | 13.9% | 194 |
| **Recommended: Gamma GLM** | **587** | 1,770 | 13.3% | 178 |

**The recommendation does not follow the lowest error.** The machine learning
model wins by 1.3 UGX — 0.05% of a typical price — while the officer acts on
movements of hundreds of shillings. The GLM is recommended on interpretable
percentage-effect coefficients, prediction intervals that cover 88.5% at a
nominal 90%, extrapolation that does not flatten at the edge of the training
range, and a refit that takes seconds.

Other results worth knowing before reading the notebooks:

- **Hypotheses.** All three nulls are rejected, and H1 survives aggregation to
  360 independent series means (Kruskal *p* = 0.0044) — so it is not an
  artefact of counting dependent rows. But region explains only **1.6%** and
  season **0.3%** of relative-price variation: significant, not important.
- **Test families disagree where it matters.** Across 5,407 comparisons the
  parametric and non-parametric families never disagreed in the 27 large-sample
  cases, but disagreed in **6.4%** of 5,380 market-pair comparisons — the
  sample size a stakeholder question actually has.
- **Dependence dominates inference.** 33.4% of series show lag-1 residual
  autocorrelation above 0.2; cluster-robust standard errors are **3.28×** the
  naive ones.
- **Leakage is measured, not asserted.** A random split reports 358 UGX
  against 616 UGX for a time-based split on the same data and model: 42%
  flattery.
- **Ablation.** Removing the lag group costs **+328 UGX (+56%)**; removing the
  geography group *improves* error by 6.9 UGX, so that group carries noise.
- **Text features: a negative result, kept.** One seed showed a 10 UGX gain.
  Refitting both configurations at 8 seeds and differencing within each seed
  gives **−1.5 UGX (SD 6.2)**, with 4 of 8 seeds favouring the features and a
  sign test *p* = 1.00. No effect is demonstrated, and the single-seed figure
  was luck. The corpus earns its place in the prototype instead, as context.

---

## 8. Data protection and ethics

- The price dataset is **market-level with no personal data by design**; this is
  privacy by design rather than privacy by redaction.
- The text corpus is minimised at collection: only `doc_id, source, date,
  title, text` are retained; **author names and affiliations are never
  requested or stored**; emails, phone numbers and URLs are stripped from the
  retained text; `doc_id` is a source-prefixed surrogate key.
- No API keys are needed by either source, so none exist in this repository.
- The request `User-Agent` carries no personal contact details.
- **Coverage bias, measured rather than asserted:** 43 monitored markets, and
  **38.7% of the modelled panel is refugee settlement markets** (37.1% of the
  cleaned panel, because lag construction drops each series' first year and
  settlement series are shorter). Conclusions do not transfer to remote rural
  markets, and settlement prices move about 1.5× as sharply month-to-month, so
  a single headline accuracy figure overstates reliability exactly where the
  stakes are highest. The sensitivity analysis quantifies the pull:
  restricting to host-community markets moves test MAE from 587 to 201 UGX and
  the persistence elasticity from 0.53 to 0.75. **How to scope this is still
  an open decision — see PLAN.md §10 item 3.**
- **Information asymmetry:** a price forecast released only to traders would
  weaken smallholders' bargaining position. Any deployment must reach farmer
  groups and the district office at the same time, in plain language.
- **Structural breaks:** COVID-19 and the 2022 inflation shock fall inside the
  training window, and panel coverage thickens roughly tenfold after 2021, so
  earlier years are not comparable in coverage and extrapolation beyond observed
  regimes is unsafe.

---

## 9. Submission checklist

- [x] Four executed notebooks (`.ipynb`) — all four execute end to end with
      zero error cells
- [x] `app/app.py` — smoke-tested with `streamlit.testing.v1.AppTest`: no
      exceptions on load or on changing any control
- [x] `<ACCESS>_raw.csv`, `<ACCESS>_text.csv`, `<ACCESS>_clean.csv`
- [x] `<ACCESS>_Stat_model.pkl`, `<ACCESS>_ML_model.pkl`,
      `<ACCESS>_recommended_model.pkl` — each verified loadable in a separate
      process
- [ ] **PDF report** — format `reports/REPORT_DRAFT.md` into Trebuchet MS
      12 pt, 1.5 spacing, justified, with the two figures inserted and
      numbered. The draft's own page budget estimates 12.0 pages; check the
      real count and use the levers listed at the end of the draft.
- [ ] **Presentation slides** — build from `reports/SLIDES_OUTLINE.md`
      (15 slides, split 8/7, with ten rehearsed defence questions)
- [ ] **Replace both access numbers** in `src/config.py` (`ACCESS`), which
      renames every artefact, then re-run the pipeline
- [ ] **Resolve the two `[VERIFY]` citations** — the exact SDG 2.c wording and
      the exact NDP IV programme name, objective number and page
- [ ] GitHub repository link
- [ ] Zipped as `B40821_B38641_MSDS1_Data Science Lifecycle.zip` — **update
      with real access numbers**
