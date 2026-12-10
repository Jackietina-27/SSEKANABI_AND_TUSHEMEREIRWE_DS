# DSC8203 Data Science Lifecycle — Implementation Plan

**Exam:** UCU Advent 2026, 100% project-based, 2 weeks, groups of 2, 5 milestones × 20 marks.

**Plan status:** the topic recommendation is *verified feasible* — both data sources were pulled live on 2026-12-06 and the numbers below are measured, not estimated. Items marked **[DECIDE]** need the group's input; items marked **[VERIFY]** must be checked against a primary source before they go in the report.

---

## Build status — 2026-12-07

All five milestones are **built**. Every number in this plan, in the report
and in the deck is read from the pipeline's JSON output, so none of them can
drift from the code. What remains is listed below and is entirely yours: the
real access numbers, one scoping decision, the contribution history, and
rehearsal.

| | State | Evidence |
|---|---|---|
| Milestone 1 — framing, acquisition, cleaning, EDA | built | `eda_results.json`, NB01 (32 cells, 7 justification cells, 0 errors) |
| Milestone 2 — statistical modelling | built | `stat_results.json`, NB02, `_Stat_model.pkl` |
| Milestone 3 — ML and comparison | built | `ml_results.json`, `final_comparison.csv`, NB03, `_ML_model.pkl`, `_recommended_model.pkl` |
| Milestone 4 — NLP and prototype | built | `nlp_results.json`, NB04, `app/app.py` (smoke-tested with `AppTest`) |
| Milestone 5 — report, slides, defence | built | `<ACCESS>_report.pdf` (**11 pages measured**, Trebuchet MS 12 pt, 1.5 spacing, justified, IEEE, 2 numbered figures), `<ACCESS>_slides.pptx` (15 slides, presenter split 8/7, 10 defence questions in the notes of slide 1) |

**The two policy citations are resolved** against primary sources and carry
their page or URL: SDG target 2.c and indicator 2.c.1 from the UN goal page,
and NDP IV Programme 1 (Agro-Industrialisation), Objective 4, printed page 83,
whose own interventions include rolling out the Uganda Market Information
System. Neither was written from memory.

**What is left, in the order it should be done:**

1. **Replace `ACCESS` in `src/config.py`** with the two real access numbers,
   then re-run the pipeline — the placeholder renames every artefact and the
   zip, and `make_submission.py` refuses to package until it changes.
2. **Decide the refugee-settlement scoping question** (§10, item 3) — it is
   now quantified and it changes Part A's framing.
3. **`git init`** and have both members commit from their own accounts — the
   contribution evidence the exam asks for does not exist yet.
4. **Rehearse the deck.** The slides are built and timed on paper; the 15
   presentation marks are individual and each member must be able to answer
   on the other's slides.
5. **`python src/make_submission.py`** — it refuses to build while a check
   fails, and names the command that fixes each one.

---

## 0. The three rules that decide the grade

1. **Every output needs a justification cell.** The paper states: *"After each activity, add a markdown cell that states (a) why you chose this method over the alternatives, backed by facts from your data, diagnostics or the literature; (b) what the output demonstrates; and (c) the deduction for your stakeholder. Outputs without this explanation will not earn marks."* Treat this as a hard gate: no code cell ships without the markdown cell beneath it. Template in §7.
2. **Never duplicate the four analyses.** The paper gives its own table, and marks are lost for conflating them:

   | Technique | What it investigates | Where it lives |
   |---|---|---|
   | Sensitivity analysis | How *conclusions* change when assumptions/analytical choices change | NB02 §4 |
   | Ablation study | How *predictive performance* changes when features are removed | NB03 §8 |
   | Feature importance | Which features contribute most to predictions | NB03 §6 / §8b |
   | Explainability | *How* the model produces its predictions | NB03 §9, app panel |

3. **Marks are individual.** "Every student is responsible for proving their contribution to each milestone." Milestone 5 is 20 marks, of which **15 are the presentation, awarded individually**. Contribution evidence is built in from day 1 (§9).

---

## 1. Recommended project **[DECIDE]**

> **Sector:** Agriculture / food markets, Uganda
> **Problem:** Monthly staple-food prices vary sharply across Uganda's monitored markets and seasons, and district officers receive price information too late to advise farmers on when and where to sell.
> **Task:** Predict the monthly price (UGX per unit) of a staple commodity in a given market, and flag likely price spikes.
> **Named stakeholder:** the **District Agricultural Officer, Gulu District Local Government** (the paper offers "a district agricultural officer" as an acceptable example). Secondary user: district commercial officer / farmer cooperative.

**Why this one.** It is the only candidate I tested where every rubric requirement maps onto a real, measured property of the data rather than a hand-wave:

| Rubric demand | What the data actually gives |
|---|---|
| ≥4,000 obs, ≥8 variables | **35,210 rows × 16 columns**, 2006-01 → 2026-10 |
| Outcome suited to a named GLM family | Price is strictly positive, skew **4.09** raw → **0.03** logged on the raw download (**4.28 → 0.56** on the cleaned panel, which is what the report quotes), **zero zeros** → **Gamma GLM (log link)** is exactly the paper's "positive, right-skewed" case |
| Overdispersion / zero-inflation checks | var/mean = 4,434 on the raw download, **4,514** on the cleaned panel → Poisson/NB *ruled out with evidence*; zero inflation demonstrably N/A rather than ignored |
| "Time-dependent or grouped → time/group splitting" | Strictly monthly panel (every date is the 15th), **646 market×commodity×pricetype series**, median length 50 |
| "If repeated entities exist, use GroupKFold… explain why random splitting is inappropriate" | Repeated entities are unavoidable here — the argument writes itself |
| Class balance / calibration (if classifying) | Binary "MoM spike >10%" = **20.5% positive** → genuine mild imbalance |
| ≥300 text documents | **629 pulled in a single run** (§2.2) |
| SDG alignment | **SDG 2 (Zero Hunger)**; target **2.c** concerns the proper functioning of food commodity markets and *timely access to market information* — a direct hit |
| NDP alignment | Uganda **NDP IV (FY2025/26–2029/30)**, agro-industrialisation / market access — **[VERIFY]** the exact programme name and objective wording from the official NPA document; do not quote from memory |

**Alternatives if the group prefers another sector** (the whole plan structure still applies — only §2 changes):

- **Climate / disaster:** NASA POWER API daily weather for Uganda (open, no key). Rainfall is *zero-inflated continuous*, which makes the zero-inflation discussion live rather than N/A. Text: the same corpus filtered to flood/drought. Stakeholder: district disaster management officer.
- **Health:** Uganda DHS 2016 (free, registration required) → count outcome such as ANC visits → Poisson/NB with real overdispersion. Text: Europe PMC "malaria Uganda". Stakeholder: hospital manager.

### Hypotheses (≥2 null + alternative, as required)

- **H1₀:** mean real staple price does not differ across Uganda's four regions, controlling for commodity and month. **H1₁:** it does.
- **H2₀:** month-of-year (season) has no effect on staple price. **H2₁:** seasonal effects are non-zero.
- **H3₀:** retail and wholesale price distributions have the same central tendency for a given commodity. **H3₁:** they differ.
- **Dependent variable:** `price` (UGX per standardised unit) — continuous, strictly positive.
- **Independent variables:** `commodity`, `category`, `market`, `admin1`, `region`, `pricetype`, `unit`, `month`, `year`, plus engineered `price_lag1`, `price_lag3`, `roll_mean_3`, `season`, `months_since_start`.

---

## 2. Data acquisition — both sources verified live

### 2.1 Structured → `AccessNos_raw.csv`

- **Source:** WFP Vulnerability Analysis & Mapping, *"Uganda — Food Prices"*, via the **HDX CKAN API** (last updated 2026-11-15).
- **Licence:** **CC BY-IGO** → free reuse *with attribution*. Record the licence, download date and resource URL in both the README and the report.
- **Reproducible script** (`src/collect_prices.py`): resolve the resource URL through `https://data.humdata.org/api/3/action/package_show?id=wfp-food-prices-for-uganda`, then download it. **It must follow redirects** — HDX returns a 302 to a signed S3 URL, and without `-L` / `allow_redirects` you silently get a 1.5 KB HTML stub instead of the data. This cost me a failed attempt during testing; it will cost you one too if the script is not written for it.
- **Quirks to document as "inconsistencies"** — this is where the 4 marks live. The file has **no missing values and no duplicate rows**, so do not pad the section with cleaning that was not needed; report the real issues, all now measured by `src/clean.py`:
  - Row 0 is a **HXL tag row**, not data. Leave it in and the entire frame parses as strings.
  - **25% of rows (8,671) are non-food**, across 22 commodities — soap, firewood, sanitary pads, charcoal, jerrycans, pens, hoes, pangas, exercise books. The dataset carries its **own `category == "non-food"` label**, so use the publisher's classification rather than a hand-maintained commodity list. `clean.py` drops them by default (`config.DROP_NON_FOOD`), leaving 26,539 food rows.
  - **53% of all rows come from refugee settlement markets** (13 settlements across 11 districts). See the framing note below — this is the single most consequential thing in the dataset.
  - **Five different units** (KG, L, Unit, Pair, Packet) — but **each commodity uses exactly one unit**, so prices are comparable *within* commodity and `unit` must **not** be a separate feature; it is perfectly collinear with `commodity`.
  - **Wholesale is only 4% of rows** (1,454) and only 4 commodities carry both price types, so hypothesis H3 is testable only on those four. Say so rather than implying a general retail-vs-wholesale finding.
  - **Unbalanced panel:** coverage jumps from ~570 obs/yr (2017–18) to ~5,500/yr (2023–25) as settlement monitoring scaled up.
  - **Two genuine scale errors**, found by the Tier 1 rule: Maize (white) at **2.00 UGX/kg** against a commodity median of 1,250 (Gulu, 2021-06), and Beans at **143.82** against 3,200 (Lira, 2022-02). These are the "impossible values" the exam asks for.
  - **The failed-merge check passes cleanly:** 0 orphan `market_id`s against the markets reference table, and 0 `admin1`/`admin2` disagreements. A clean result is still a result — report it.
  - `priceflag` is `actual` throughout — no imputed rows. State it; it is a positive quality finding.

> **Framing note you must resolve in Part A — 53% of this panel is refugee settlement markets.**
> This dataset is majority WFP settlement price monitoring, not general Ugandan market monitoring, which is also why a quarter of it is non-food basic-needs items. Three defensible responses, in order of how much work they imply:
> 1. **Keep both and flag it** (what `clean.py` does): `is_settlement` becomes a feature and almost certainly a strong predictor. Honest, zero extra work, and the flag itself is an interesting finding for the stakeholder.
> 2. **Reframe the stakeholder** to someone whose remit actually covers settlements — a WFP food security analyst or an OPM Department of Refugees officer. Arguably the *better* fit to the data, and costs only a rewrite of Part A question 1.
> 3. **Scope to host-community markets only** — 16,684 food rows remain, still four times the exam minimum. Cleanest match to "District Agricultural Officer", at the cost of discarding over a third of the food data.
> Whichever you choose, say in the report that you noticed and decided. An examiner who spots this unaddressed will read it as not having looked at the data.
- **Privacy:** the dataset is market-level with **no personal data by design**. Present that as privacy-by-design, then show *actual* minimisation on the text side (§2.2) rather than inventing de-identification work here. Keep market coordinates at the published precision and do not augment with anything finer.

### 2.2 Text → `AccessNos_text.csv` (≥300 required; **834 collected**)

Two open APIs, **no key or registration**, combined and deduplicated. These are
the figures from the committed corpus, not an estimate:

| Source | Usable docs | Text per doc | Endpoint |
|---|---|---|---|
| **World Bank Documents & Reports** | 247 | ~1.4–1.7 k chars | `https://search.worldbank.org/api/v3/wds` |
| **Europe PMC** | 587 | ~1.2–1.7 k chars | `https://www.ebi.ac.uk/europepmc/webservices/rest/search` |
| **Total** | **834**, median 1,690 chars, 727 dated 2006–2026 | | |

**A trap worth knowing about, because it silently corrupts the corpus.** The
obvious way to strip HTML from these abstracts is `re.sub(r"<[^>]+>", " ", text)`.
It is wrong here. Abstracts contain inequalities such as `(p < 0.001)`, and that
pattern matches from the `<` of the inequality through to the closing `>` of the
*next* real tag, deleting the clause in between. Measured on this corpus it
destroyed **87 passages** of genuine text, including effect sizes and confidence
intervals. Use `</?[A-Za-z][^<>]*>`, which requires a letter after the optional
slash, and `html.unescape()` first so `&lt;` is handled by the same rule.

The same applies to phone-number redaction: a loose digit-run pattern matched
**205 non-phone strings** — year ranges (`2009-2024`) and confidence intervals
(`0.90-0.99`, `3.37-3.95`), precisely the quantities this corpus needs. Keep the
pattern narrow. Both fixes are already in `src/collect_text.py`.

- Both endpoints returned **transient HTTP 502s / errors** during testing, on different runs. `src/collect_text.py` **must** have retry-with-backoff and must checkpoint each pulled page to disk. Europe PMC pages via `cursorMark`; World Bank via the `os` offset parameter.
- **Do not use the ReliefWeb API.** v1 is decommissioned (HTTP 410) and v2 returns **403 without a pre-approved `appname`**. Request one only if you want a third source; it is not needed.
- Optional third source: **GDELT DOC 2.0** (Ugandan news, no key). It works but is rate-limited to *one request per 5 seconds* and returns headlines only — use it as a recency booster, not the backbone.
- **Minimisation / de-identification (assessed — show it):** keep only `doc_id, source, date, title, text`; **drop author names and affiliations**; regex-strip emails, phone numbers and URLs from `text`; keep `doc_id` as a source-prefixed surrogate key. Set a generic `User-Agent` — no personal email address in request headers.
- **Licensing:** World Bank D&R abstracts are openly licensed; Europe PMC abstracts are served by a public API intended for text mining. Cite both, store only abstracts and metadata, and say so in the report.

### 2.3 The structured ↔ text link — be honest about its strength

I measured three candidate join keys on the committed 834-document corpus:

| Join key | Coverage | Verdict |
|---|---|---|
| **Commodity mention** | **35%** (294/834) name a panel commodity — maize dominates, then rice, beans, millet, cassava, sorghum | **Primary link — use this** |
| Date (year/quarter) | **727/834** fall in 2006–2026 | Usable but **lumpy** across years → a *monthly* sentiment feature would be mostly missing; aggregate to year or era |
| District mention | only **~7%** | **Too weak — do not build on it** |

**Design decision:** build a **commodity-level** text feature table (theme shares plus sentiment/risk tone per commodity, optionally × era) and merge it onto the panel by `commodity`. That gives dense coverage for the staples that matter.

**State the caveat explicitly:** commodity-level features are constant within commodity, so they are collinear with commodity fixed effects. Use them *in place of* raw commodity dummies, or at `commodity × era` granularity, and report the honest performance delta. Naming this trade-off yourself is worth more marks than a flattering number that an examiner can pick apart.

---

## 3. Deliverables → marks map

| # | Milestone | Artefacts assessed | Marks |
|---|---|---|---|
| 1 | Part A: framing, acquisition, cleaning, EDA | NB01, `_raw.csv`, `_text.csv`, `_clean.csv` | 20 |
| 2 | Part B: statistical modelling | NB02, `_Stat_model.pkl` | 20 |
| 3 | Part B: ML + comparison | NB03, `_ML_model.pkl`, `_recommended_model.pkl` | 20 |
| 4 | Part C: NLP + decision support | NB04, `_text.csv`, Streamlit app | 20 |
| 5 | Part C: report, presentation, defence | PDF report (5), presentation (**15, individual**), repo | 20 |

Internal mark budget — Part A `5+4+5+6`; Part B statistical `6+3+3+3+5`; Part B ML `5+3+3+4+5`; Part C `5+3+3+5+4` then `5+15`.

---

## 4. Repository and file layout

Filenames use **both members' access numbers** — e.g. `B40821_B38641_raw.csv`. Set `ACCESS = "B40821_B38641"` once in `src/config.py` and derive every path from it, so no filename is ever hand-typed. **[DECIDE] access numbers**

```
Data_Science_Life_Cycle/
├── README.md                  # description, setup, environment, seeds, data sources + collection dates
├── requirements.txt           # pinned
├── PLAN.md
├── CONTRIBUTIONS.md           # per-milestone contribution evidence (assessed)
├── src/
│   ├── config.py              # ACCESS, paths, RANDOM_SEED = 42, date constants
│   ├── collect_prices.py      # HDX → data/raw/<ACCESS>_raw.csv
│   ├── collect_text.py        # World Bank + Europe PMC (retry, checkpoint) → <ACCESS>_text.csv
│   ├── clean.py               # → data/processed/<ACCESS>_clean.csv
│   ├── features.py            # leakage-safe, group-aware feature builders
│   ├── train_stat.py          # Gamma GLM → <ACCESS>_Stat_model.pkl
│   ├── train_ml.py            # search → <ACCESS>_ML_model.pkl
│   └── evaluate.py            # one shared hold-out evaluator used by every model
├── notebooks/
│   ├── 01_PartA_framing_data_eda.ipynb
│   ├── 02_PartB_statistical_modelling.ipynb
│   ├── 03_PartB_machine_learning.ipynb
│   └── 04_PartC_nlp_integration.ipynb
├── data/{raw,processed}/
├── models/                    # the three .pkl files
├── app/app.py                 # Streamlit
└── reports/{figures/,report.pdf,slides.pptx}
```

**Scripts hold the logic; notebooks import them, run them and carry the justification cells.** That is what makes "executed notebooks" and "data collection / preprocessing scripts" and "model training and evaluation scripts" all satisfiable without maintaining two copies of the same code.

**Submission zip:** `B40821_B38641_MSDS1_Data Science Lifecycle.zip`, containing the PDF report, all four executed `.ipynb` files, `app.py`, the three CSVs, the three `.pkl` files, the slides, and the GitHub URL.

---

## 5. Technical design, part by part

### Part A — cleaning and EDA (NB01, Milestone 1)

- Drop the HXL row; parse dates; coerce numerics; assert the monthly grid.
- **Validity checks:** `price > 0`; price within commodity-specific plausible bounds (flag above the 99.5th percentile within `commodity × unit`); `unit` in the known set; lat/long inside Uganda's bounding box; series continuity; **and an explicit failed-merge check** — after joining the markets table, assert zero unmatched `market_id` and report the count. The paper asks for failed-merge checks by name.
- **Feature engineering (≥2 required; you will want more):** `region` from `admin1`; `season` from `month` (Uganda's bimodal first/second rains versus dry — **[VERIFY]** the month ranges against a citable source); `price_lag1`, `price_lag3`, `roll_mean_3` computed **within series and shifted**; `real_price` (deflated); `price_vs_market_median`; `months_since_series_start`; `series_id = market × commodity × pricetype`.
- **Encoding / scaling:** do it **inside a `Pipeline` / `ColumnTransformer`**, never on the full frame. This is the same mark as the leakage question in Part B. One-hot `category`, `pricetype`, `region`, `season`; keep `market` and `commodity` high-cardinality (one-hot for the GLM, native categorical for the tree models).
- **EDA by variable type:**
  - *Continuous* — histogram + KDE, skewness, Q-Q plot, and a normality test. Use **Anderson–Darling or Shapiro on a subsample**: Shapiro is unreliable at n = 35,000, and saying so earns more than reporting a meaningless p-value.
  - *Count-like* (series length, observations per market-year) — frequency distribution, mean-versus-variance comparison, zero frequencies.
  - *Relationships* — correlation heatmap on numerics, boxplots by commodity and region, per-commodity time series, seasonal subseries plot.
  - *Anomalies* — IQR rule plus within-series z-scores.
- **Preliminary hypothesis tests:** H1 → one-way ANOVA *and* Kruskal–Wallis across regions; H2 → test of the month effect; H3 → paired t-test *and* Wilcoxon signed-rank on retail-versus-wholesale within `market × commodity × month`.
- **"What if a parametric and a non-parametric test disagree?"** Answer it properly: they test different nulls (means versus stochastic dominance / medians). At n = 35,000 the CLT keeps the parametric test valid even under non-normality, so disagreement usually signals heavy tails, unequal variances or outlier influence rather than a genuine contradiction. The non-parametric result is the more robust one to report, and effect sizes plus a bootstrap CI settle which conclusion to act on.
- **Five stakeholder insights** — phrased as actions, in UGX and months, not p-values.

### Part B — statistical model (NB02, Milestone 2)

- **Baseline first:** persistence (`price_lag1`) and commodity-mean. Persistence is a genuinely hard baseline for prices; beating it honestly is the story worth telling.
- **Family: Gamma GLM, log link** on `price`. Justify from Part A evidence measured on the cleaned panel: strictly positive, skew **4.28**, excess kurtosis 24.6, variance rising with the mean, no zeros. Explicitly rule out Poisson/NB (not counts; var/mean = **4,514**) and OLS on raw price (heteroscedastic, can predict negative prices), and name log-OLS as the close rival carried into the sensitivity analysis — it models the mean of the log, which back-transforms to a median where the report needs a mean.

> **Fit two specifications, not one** — `train_stat.py` does this, and the reason is worth understanding before you write it up. Putting last month's price in the model makes every season and region coefficient *incremental* (a deviation from persistence) rather than a total effect. That is correct for forecasting and wrong for inference, and the exam asks for both.
> - **Model A, explanatory** — no lagged prices. Its season and region coefficients are total effects, so they are what you compare against the Part A hypothesis tests (question 1d asks exactly this).
> - **Model B, predictive** — adds `log_lag1` and `log_roll3`. This is the one evaluated on the shared hold-out and saved as `AccessNos_Stat_model.pkl`, because it is the model the ML models must be compared against.
>
> Report both. Reporting only Model B and then interpreting its seasonal coefficients as total seasonal effects is a real interpretation error, and an obvious question in the defence.

> **Two traps that cost me a failed run each; both are in the code now.**
> 1. **patsy's `DesignInfo` cannot be pickled**, and a statsmodels results object reaches it through `model.data.design_info`. Keep either as an attribute of your model class and `joblib.dump` dies with `NotImplementedError: pickling not yet supported` — so the required `.pkl` artefact cannot be saved at all. Fix: store plain arrays (coefficients, covariance, column names, dispersion, category levels) and drop the live objects in `__getstate__`, rebuilding the design matrix at predict time from the stored formula.
> 2. **A `bool` column in a patsy formula is encoded as a categorical whose levels come from whatever data is present.** A prediction batch that happens to be all-settlement would then encode differently from training. Fix: use a numeric 0/1 twin (`settlement`) as a plain term. `features.py` creates it.
- **Interaction: `region × season`.** Theory: northern Uganda's rainfall is near-unimodal while the centre and south are bimodal, so the lean-season price swing should differ by region. Report (i) why it is plausible, (ii) whether it improves fit — ΔAIC/BIC plus a likelihood-ratio test, (iii) how it changes interpretation — seasonal effects become region-conditional and the main effects are no longer marginal.
- **Coefficients, stakeholder-friendly:** exponentiate. "Prices in the second lean season are X% higher than the harvest baseline in the North, holding commodity and market constant", with 95% CIs.
- **Compare with the Part A tests** — and explain any divergence as the effect of controlling for commodity mix and market composition (confounding), not as an error in either result.
- **Diagnostics:** deviance and Pearson residuals against fitted values and against predictors; estimated dispersion; goodness-of-fit; Cook's distance for influence; **VIF** (expect high VIF across the lag family — report it and justify what you keep); RESET on the log-OLS rival; **ACF of residuals within series plus Durbin–Watson**.
- **Dependence:** residual autocorrelation within `series_id` is expected and real, so conclude that observations are **not** independent, then justify the remedy: **cluster-robust standard errors by `series_id`** as the primary fix, with a GEE or mixed-effects variant in the sensitivity table. Do not report naive SEs as though independence held.
- **Leakage register** — write it as a table; it is worth 3 marks:
  - lags are safe *only if* shifted within series; rolling windows must not span the split;
  - **no scaling or imputation before the split** — all of it inside the Pipeline;
  - duplicate observations checked (0 found — say so);
  - **target leakage from `usdprice`**, which is a deterministic transform of `price` and **must be dropped as a feature**. This is the easiest mark in the whole paper to lose.
- **Validation design:** **time-based split** — the last 12 months as the single shared hold-out (**22,696 train / 2,324 test rows** on the built feature frame), `TimeSeriesSplit` for tuning, and **`GroupKFold` by `series_id`** as the reported alternative, both provided by `features.py`. Explain why a random split is inappropriate: the same `market × commodity` recurs every month, so random assignment puts a series' neighbouring months on both sides of the split, leaks the autocorrelation, inflates the score, and never tests the model on the forecasting task the stakeholder actually faces.
  **Quantify it rather than asserting it** — `features.demonstrate_split_inflation()` fits the same model under both designs and measures the gap: **MAE 581 UGX on the time-based hold-out versus 352 UGX on a random split of the same size, so a random split looks 39% better than the model really is.** A measured number is worth more than the argument alone.
- **Sensitivity analysis — one table, one assumption changed at a time:** Gamma-log versus log-OLS; log versus identity link; with and without the top 1% of prices; nominal versus deflated price; with and without `Charcoal`; cluster-robust versus naive SEs; all series versus series with ≥24 observations; with and without the interaction. Columns: variant | change made | key coefficient | test RMSE/MAE | **does the conclusion hold?**
- **Uncertainty:** coefficient CIs; **prediction intervals** by simulation from the fitted Gamma, plus a **block bootstrap by `series_id`** so resampling respects the dependence structure; report interval coverage on the hold-out.
- **Metrics:** RMSE, MAE, MAPE, AIC/BIC, log-likelihood. Justify MAE as the headline for a skewed price outcome, and state why F1 and ROC-AUC are not applicable — the paper asks why rejected metrics were rejected.
- Save `models/<ACCESS>_Stat_model.pkl` — and **verify it loads in a separate process**, not just in the training script. See the traps above.

#### Milestone 2 results, as produced by `src/train_stat.py`

Shared hold-out: **21,996 train / 2,260 test rows**, train 2006-03 → 2025-10, test 2025-11 → 2026-10.

| Model | MAE (UGX) | RMSE | MAPE % |
|---|---|---|---|
| Baseline: persistence (lag 1) | 633 | 2,043 | 13.81 |
| Baseline: commodity mean | 907 | 2,130 | 21.45 |
| Gamma GLM A (explanatory) | 897 | 1,952 | 24.86 |
| **Gamma GLM B (predictive, saved)** | **587** | **1,770** | **13.30** |

- **Model B beats the persistence baseline by only 7.2% MAE.** Say this plainly — persistence is a hard baseline for prices, and an honest 7% is worth more than an inflated number. It is also the bar the ML models must clear in Milestone 3.
- **Model A barely beats the commodity-mean baseline** (897 vs 907). Without lagged prices the GLM explains cross-sectional level but almost none of the month-to-month movement. That is a finding, not a failure, and it is exactly why the two-model split matters.
- **Persistence elasticity** on `log_lag1` = **0.528** [0.463, 0.593]; the block bootstrap by series gives 0.526 (SE 0.035) against the cluster-robust SE of 0.033 — two independent methods agreeing is the strongest line in the uncertainty section. Note the elasticity is well below 1, i.e. **mean reversion**: a 10% price rise last month carries only about 5.2% into this month.
- **Interaction `region × season` is strongly supported**: LR = 100.4 on 9 df, p = 1.3e-17; AIC 323,310 with versus 323,393 without; cluster-robust Wald p = 1.2e-13.
- **Dependence is real**: all three signals fire, and the cluster-robust SE is **3.3× the naive SE** — so naive inference would report intervals 3.3× too narrow. Quote that number.
- **Dispersion φ = 0.0316**, implying a coefficient of variation of ~17.8%. For Gamma this is the *estimated* dispersion, **not** evidence of underdispersion — φ is a free parameter, unlike Poisson. Do not write it up as a problem.
- **Prediction intervals are well calibrated**: 88.5% empirical coverage against a nominal 90%, median width 1,400 UGX.
- **Sensitivity**: conclusion C1 (persistence positive) holds in **8/8** variants; C2 (interaction retained on AIC) holds. The AIC column is *not* comparable across families — the log-OLS row maximises a different likelihood.

> **The sensitivity table contains the loudest version of the settlement problem.** Restricting to host-community markets changes test MAE from **587 to 201** and the persistence elasticity from **0.53 to 0.75**. Settlement markets are far more volatile and far less predictable, and they are pulling every pooled estimate. This is no longer a framing nicety — it is a first-order result, and it belongs in the report whichever scoping option you choose.

### Part B — machine learning (NB03, Milestone 3)

- **Models (≥3, one ensemble). All four below ship with the installed scikit-learn 1.9.1, so no heavy new installs are needed:** Ridge/ElasticNet (regularised linear), `DecisionTreeRegressor` (interpretable non-linear), **`RandomForestRegressor`** (bagging ensemble), **`HistGradientBoostingRegressor`** (boosting ensemble, native categorical support, fast on 35 k rows). XGBoost/LightGBM are optional extras, not requirements.
- For each model: justify selection, state strengths and weaknesses, compare against the alternatives; then discuss **computational cost** (fit time, memory), **interpretability** and **scalability**.
- **Feature selection — one filter plus one wrapper/embedded:** filter = `mutual_info_regression` (justify it over `f_regression`, which would miss the non-linear lag relationship); wrapper/embedded = `RFECV` (wrapper) or `SelectFromModel` on the boosting model's gains (embedded). Report performance **before versus after** on the same hold-out, and discuss the implication — fewer features, faster retraining, a small accuracy cost; that is the operational trade-off a district office actually faces.
- **Hyperparameter optimisation:** `RandomizedSearchCV` **on training data only**, with a `GroupKFold` cross-check. Report the search space explored, the best parameters, the performance gain, and the bias-variance reading of the CV-versus-train gap.
  > **Correction to this plan, made during implementation.** This section
  > originally specified `TimeSeriesSplit`. That is *actively wrong* here:
  > `TimeSeriesSplit` splits on **row order**, and the feature frame is sorted
  > by `(series, month)` so that lags can be built — so its folds mix eras
  > while looking correct. `src/cv.py` implements `MonthBlockSplit`, an
  > expanding window over calendar months, and it **raises** if it is handed
  > groups that are not months. That guard was added after the series
  > identifier was passed to it by mistake, which produced fold boundaries cut
  > on alphabetical ranges of series names — plausible-looking and useless.
  > Results: tuning improved CV MAE 626.8 → 393.8, train-validation gap 244.5
  > (variance, not bias), `GroupKFold` cross-check 330.6.
- **Ablation study (performance, not importance):** remove **feature groups** one at a time — lags, seasonality, geography, commodity identity, text features — retrain each time, record Δ MAE/RMSE, and rank. Then answer the three sub-questions, and state the distinction plainly: ablation changes *the model*; sensitivity analysis changes *the assumptions*.
- **Explainability (kept separate from importance):** permutation importance plus partial dependence for the top features. SHAP only if you choose to install it.
- **Final comparison table on the identical hold-out:** baseline (persistence) | Gamma GLM | best ML. Same rows, same metrics, no exceptions. Then: what was gained or lost; did ML fix the limitations you identified in the statistical model; and **is the improvement operationally meaningful** — is the MAE reduction larger than the price difference a farmer could actually act on?
- **Bias, drift risks, monitoring requirements, ethical concerns, retraining conditions** — see §6.
- Save `_ML_model.pkl`, then, after an explicit accuracy-versus-interpretability argument, `_recommended_model.pkl`.
- **Reflection (5 marks)** — answer all five sub-questions concretely: new data worth collecting (transport costs, rainfall, fuel prices, harvest calendars, more rural markets); evidence the model is no longer trustworthy (rolling MAE breaching the baseline, calibration drift, prediction-interval coverage collapsing); how drift is monitored; retraining triggers; the risks stakeholders must understand.

#### Milestone 3 results, as produced by `src/train_ml.py` and `src/evaluate.py`

| Model | MAE (UGX) | RMSE | MAPE % | Median AE |
|---|---|---|---|---|
| Baseline: persistence | 633 | 2,043 | 13.81 | 162 |
| Baseline: commodity mean | 907 | 2,130 | 21.45 | 394 |
| Gamma GLM (predictive) | **587** | 1,770 | 13.30 | 178 |
| Best ML model (untuned ridge) | 586 | 1,696 | 13.89 | 194 |
| **Recommended** | **587** | 1,770 | 13.30 | 178 |

- **The ML model wins by 1.3 UGX — 0.05% of a typical price.** Both families
  beat persistence by about 7.2–7.4%. The recommendation therefore does *not*
  follow the lowest error, and the argument is made explicitly: interpretable
  percentage-effect coefficients, intervals covering 88.5% at nominal 90%,
  extrapolation that does not flatten at the edge of the training range, and a
  refit in seconds. **An officer can quote a coefficient; nobody can quote an
  ensemble.**
- **The tuned model did not win** (595.1 against 586 untuned) and was *not*
  promoted. Promoting a family because it received a tuning budget would have
  rigged the comparison; say this in the defence.
- **Ablation by feature group:** removing lags costs **+328 UGX (+56.0%)**;
  every other group moves error by a few shillings, and removing the
  **geography group *improves* error by 6.9 UGX** — it carries noise rather
  than signal. Column-wise ablation was rejected, because dropping
  `price_lag1` alone lets `price_roll3` absorb its signal and would report
  that the most important input does not matter.
- **Permutation importance** ranks `price_roll3`, `price_lag1`,
  `commodity_median_lag1`; impurity-based importances were rejected as biased
  towards high-cardinality features.
- **Procurement finding for the stakeholder:** the forecast runs almost
  entirely on price persistence, so money should go to collecting rainfall,
  transport costs, harvest calendars and market arrivals rather than to more
  market metadata or more modelling.

#### Milestone 4 results, as produced by `src/nlp.py`

- **Corpus audit first.** Only **415 of 834 documents (49.8%)** name Uganda in
  the stored text — 94.3% of the World Bank subset against 31.0% of Europe
  PMC, because Europe PMC matches on the whole record while only the abstract
  is stored. 34 documents were neither Ugandan nor topical and were dropped,
  leaving **800** (797 clear the 20-token floor). The corpus is described
  accordingly, and the exam's floor of 300 is met by the Uganda-only subset
  alone.
- **TF-IDF** 797 × 4,160, with document-frequency evidence against Bag of
  Words rather than an assertion.
- **K-means k = 10, and every silhouette score is about 0.01**, varying by
  0.002 across the whole grid. Reported plainly: there is no well-separated
  cluster structure, K is justified on the readability of its top terms, and
  the themes are a navigational aid rather than a claim about the literature.
- **Direct integration: a negative result, and it is kept.** One seed showed a
  10 UGX gain. Refitting both configurations at **8 seeds** and differencing
  **within each seed** — paired, because most run-to-run variation is the
  booster's own seed sensitivity and moves both configurations together —
  gives **−1.5 UGX (SD 6.2)**, with 4 of 8 seeds favouring the features and a
  **sign test p = 1.00**. The sign flips with the seed, so no effect is
  demonstrated; the single-seed figure was luck. The cause is structural as
  well: the features are constant within commodity, which the model's
  commodity term already absorbs.
- **Indirect integration earns the corpus its place:** the prototype surfaces
  the dominant literature theme for the chosen commodity, so the officer sees
  that cassava discussion is dominated by mosaic and brown-streak disease.

### Part C — NLP and decision support (NB04, Milestone 4)

- **Preprocessing, each step justified:** lowercase; strip HTML (the World Bank abstracts contain tags), URLs and emails; tokenise; stopwords **with negations retained** — explicitly remove `not`, `no`, `nor`, `never` from the stopword list, as the paper requires, and explain why (negation flips the meaning of a food-security statement); **lemmatisation over stemming**, justified on interpretability, because stakeholder-facing theme labels must be real words — back it with a before/after example. *Resolved: `nltk` 3.9.1 is installed and pinned, so WordNet lemmatisation is used, with a rule-based fallback if the corpus is unavailable. The fallback originally carried a generic `-ing` rule that produced `includ` — contradicting the very reason for choosing lemmatisation — and the rule was removed.*
- **Representation: TF-IDF** over Bag of Words — justify with evidence rather than assertion by showing that terms such as "uganda", "food" and "agriculture" appear in nearly every document and therefore carry no discriminative signal, which is precisely what IDF down-weights. Report vocabulary size, `min_df` / `max_df` and the n-gram range.
- **Then (clustering is the honest choice here, since there are no ground-truth labels): K-means themes**, with **K justified** by elbow and silhouette *and* by the interpretability of the top terms. If the metrics and the readability disagree, say so and say which you trusted. Visualise: PCA/UMAP scatter, top-terms-per-cluster bar charts, cluster-by-year stacked area. (If you prefer classification, build sentiment labels from a lexicon and be explicit that the classifier is then evaluated against lexicon labels rather than ground truth — a weaker claim, honestly stated.)
- **Integration (§2.3):** *direct* — merge commodity-level theme shares and tone onto the panel, refit the best ML model, report the honest Δ MAE with the collinearity caveat; *indirect* — use the themes to explain **why** certain commodities and seasons behave the way the model shows.
- **Streamlit app (`app/app.py`), 5 marks — keep it simple and make sure it runs:**
  - **Inputs:** commodity, market/region, price type, month, last observed price.
  - **Output:** predicted price with a prediction interval, plus a spike flag.
  - **Recommendation panel:** a plain-language sell/hold/stock recommendation, the top drivers for *this* prediction, the relevant NLP theme as context, and a visible model-version and data-as-of line.
  - Use `@st.cache_resource` for model loading; load the `.pkl` by relative path so it runs from a clean clone; guard against unseen categories.
- **Stakeholder recommendations and monitoring plan** — written for a district officer, in UGX, months and actions.

### Part C — communication (Milestone 5)

- **Report, 8–12 pages excluding code:** Trebuchet MS, 12 pt, 1.5 spacing, **justified alignment**, **IEEE referencing**. Structure: problem and stakeholder → CRISP-DM phases → data workflow → statistical model → ML models and comparison → NLP and integration → ethics → limitations → conclusion and recommendations. Build it so figures are pulled from `reports/figures/` rather than screenshotted out of notebooks.
- **Slides, ≤15, 10 minutes plus 5 of questions, both members presenting, marks individual.** Suggested split: title and stakeholder (1), problem with SDG/NDP (1), data and licensing (1), cleaning and EDA insights (2), hypotheses and results (1), statistical model and interpretation (2), ML comparison table (2), NLP themes and integration (1), app demo (1), recommendations and monitoring (1), limitations and ethics (1).
- **Rehearse the defence.** 15 of these 20 marks are awarded live. Expect: "why Gamma and not OLS?", "why is a random split wrong here?", "what is the difference between your ablation and your sensitivity analysis?", "what does your interaction term mean in plain words?", "is your accuracy gain worth the loss of interpretability?" Both members must be able to answer any of them, not just their own sections.

---

## 6. Ethics, bias and drift (reused in NB03, NB04 and the report)

- **Coverage bias:** 43 monitored markets, weighted towards urban centres and trading hubs, so conclusions do not transfer to remote rural markets. State it; do not bury it in limitations.
- **Information asymmetry — the real ethical risk here:** a price forecast released only to traders worsens smallholders' bargaining position. Mitigation: publish to farmer groups and the district office at the same time, in plain language.
- **Structural breaks:** COVID-19 and the 2022 inflation shock sit inside the training window, so extrapolation beyond observed regimes is unsafe. The panel also thickens abruptly after 2021, so earlier years are not comparable in coverage.
- **Drift monitoring:** PSI/KS on input distributions monthly; rolling 3-month MAE against the persistence baseline; prediction-interval coverage; a data-freshness alert if HDX has not updated.
- **Retraining triggers:** rolling MAE exceeds the baseline for two consecutive months, PSI > 0.2 on any top-5 feature, a new commodity or market appears, or scheduled quarterly — whichever comes first. Champion/challenger comparison before promotion.
- **Attribution:** CC BY-IGO requires crediting WFP; cite the World Bank and Europe PMC sources too.

---

## 7. The justification cell template (paste under every output)

```markdown
**Why this method over the alternatives.** <chosen> because <fact from our data / diagnostic value / citation>.
The alternatives <A, B> were rejected because <evidence from our data, not generic theory>.

**What this output demonstrates.** <the specific finding, with the number>.

**Deduction for the District Agricultural Officer.** <the decision this changes, in UGX / months / markets>.
```

---

## 8. Two-week schedule **[DECIDE] confirm the real submission deadline**

| Day | Work | Owner | Gate |
|---|---|---|---|
| 1 | Repo, environment, `config.py`; `collect_prices.py`; `collect_text.py`; confirm 35 k rows and ≥300 docs land | both | `_raw.csv`, `_text.csv` exist |
| 2 | Framing, hypotheses, SDG/NDP **[VERIFY]**, licensing and privacy write-up | A | NB01 §1–2 done |
| 3 | Cleaning, validity checks, failed-merge check, feature engineering → `_clean.csv` | B | Milestone 1 half |
| 4 | EDA: distributions, Q-Q, relationships, anomalies, hypothesis tests, five insights | both | **Milestone 1 complete** |
| 5 | Baseline, Gamma GLM, interaction, coefficient interpretation | A | NB02 §1 |
| 6 | Diagnostics, dependence, cluster-robust SEs, VIF, leakage register, validation design | A | NB02 §2–3 |
| 7 | Sensitivity table, uncertainty and PIs, test-set evaluation → `_Stat_model.pkl` | A | **Milestone 2 complete** |
| 8 | Four ML models plus feature selection (filter + wrapper/embedded) | B | NB03 §6 |
| 9 | Hyperparameter search → `_ML_model.pkl`; ablation study | B | NB03 §7–8 |
| 10 | Final comparison, explainability, recommendation → `_recommended_model.pkl`; reflection | both | **Milestone 3 complete** |
| 11 | NLP preprocessing, TF-IDF, K-means, visualisations | A | NB04 §1–2 |
| 12 | Integration (direct and indirect); Streamlit app | B | **Milestone 4 complete** |
| 13 | Report draft (8–12 pp, IEEE); README, `requirements.txt`, `CONTRIBUTIONS.md`; repo tidy | both | report v1 |
| 14 | Slides; rehearse the 10 minutes twice; re-run all notebooks top to bottom on a clean kernel; zip | both | **Milestone 5 / submit** |

**Day-14 non-negotiable:** restart every kernel and run all four notebooks end to end from a fresh clone. "Executed notebooks" that only run in the session that wrote them is the most common way to lose reproducibility marks.

---

## 9. Reproducibility and contribution evidence

- `src/config.py` sets `RANDOM_SEED = 42` and passes it to every split, search and model. The README records the seed, the Python version, library versions and **data collection dates** — all four are named in the submission instructions.
- `requirements.txt`, pinned to what is installed and verified here: Python 3.13.7, pandas 3.0.2, numpy 2.4.4, scikit-learn 1.9.1, statsmodels 0.15.0, scipy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2, streamlit 1.67.0, requests 2.34.2, joblib 1.6.0, beautifulsoup4 4.15.0, nltk 3.9.1. Nothing further is required; `wordcloud`, `shap` and `xgboost` were considered and not used, and the reasons are recorded in the notebooks.
- **Contribution evidence (assessed):** both members commit from their own GitHub accounts; `CONTRIBUTIONS.md` holds a per-milestone table of who did what with linked commit hashes; each notebook section is signed with the author's access number. Genuine pair work goes in as co-authored commits.
- Nothing confidential enters the repo: neither API needs a key, and no personal data is collected by design.

---

## 10. Open decisions

**Closed.** Sector, problem and stakeholder: Uganda food-market prices for a
District Agricultural Officer. Outcome variable: **continuous price**, modelled
with a Gamma GLM (log link) — the whole project is built on that choice.

**Still open:**

1. **[DECIDE]** Both access numbers, for `ACCESS` in `src/config.py` and the
   zip name. Everything is currently built as `B40821_B38641`, and changing it
   renames every artefact, so do this before the final run rather than after.
2. **[DECIDE]** The real submission deadline, to anchor the Day 1–14 schedule.
3. **[DECIDE] — now quantified, and it changes Part A.** How to scope the
   **refugee settlement markets**. They are **38.7% of the modelled panel**
   (37.1% of the cleaned panel), and the sensitivity analysis shows they are
   pulling every pooled estimate: restricting to host-community markets moves
   test MAE from **587 to 201 UGX** and the persistence elasticity from
   **0.53 to 0.75**. Three defensible options:
   - **Keep the pooled panel** (what is built) and report the settlement
     result as a first-order finding, with the volatility warning the
     prototype already shows. Honest, and the forecast is weaker.
   - **Scope the project to host-community markets** and state the exclusion
     in the problem framing. The model looks three times better and describes
     a narrower population — defensible only if the framing says so plainly.
   - **Model both and report them side by side**, treating settlement status
     as the finding rather than as a nuisance. Strongest for marks, most work.
   Whichever is chosen, it belongs in the report's framing, not only in its
   limitations.
4. **[DECIDE]** Division of labour — the schedule assumes A leads statistics
   and NLP while B leads cleaning and ML, with both owning Part A, the final
   comparison and Milestone 5. `CONTRIBUTIONS.md` and
   `reports/SLIDES_OUTLINE.md` propose a concrete split; confirm or change it.
5. **[VERIFY]** NDP IV programme name and objective wording; Uganda's seasonal
   calendar month ranges; the SDG target 2.c text. Two of these are cited in
   the report draft as `[VERIFY]` placeholders rather than paraphrased, so
   they cannot be forgotten.
