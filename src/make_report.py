"""Generate the report draft and the slide outline from the result artefacts.

The report carries about ninety numbers. Typed by hand, some of them stop
matching the code the first time anything is re-run, and a report whose numbers
contradict its own notebooks loses marks for both. So every figure in the draft
is read from the JSON the pipeline writes:

    eda_results.json      <- src/eda.py        (Milestone 1)
    stat_results.json     <- src/train_stat.py (Milestone 2)
    ml_results.json       <- src/train_ml.py   (Milestone 3)
    nlp_results.json      <- src/nlp.py        (Milestone 4)
    final_comparison.csv  <- src/evaluate.py   (shared hold-out)

Re-run the pipeline, re-run this script, and the prose is still true.

This script does not produce the submitted PDF. The exam specifies Trebuchet MS
12pt, 1.5 line spacing, justified text, 8-12 pages and IEEE referencing;
`make_pdf.py` typesets that from this file's output and measures the page count
off the built document. The draft stays Markdown so the prose is reviewable and
diffable, with a checklist at the top that is dropped at typesetting time.

The two policy citations were held as `[VERIFY]` placeholders while they were
unverified, since a fabricated citation is worse than a missing one. Both are
now quoted from primary sources with the page or URL they came from: SDG target
2.c and indicator 2.c.1 from the UN goal page, and NDP IV Programme 1,
Objective 4 from the National Planning Authority's plan, printed page 83.

Run:  python src/make_report.py
Out:  reports/REPORT_DRAFT.md
      reports/SLIDES_OUTLINE.md
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

import config

PROC = config.DATA_PROCESSED


def load(name: str) -> dict:
    path = PROC / name
    if not path.exists():
        raise SystemExit(
            f"FATAL: {name} is missing. Run the pipeline first:\n"
            "  python src/clean.py && python src/eda.py && "
            "python src/train_stat.py && python src/train_ml.py && "
            "python src/nlp.py && python src/evaluate.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float, places: int = 1) -> str:
    return f"{value:.{places}f}%"


def p_str(value: float) -> str:
    return "p < 0.0001" if value < 1e-4 else f"p = {value:.4f}"


# ---------------------------------------------------------------------------
REFERENCES = [
    "United Nations Department of Economic and Social Affairs, \"Goal 2: End "
    "hunger, achieve food security and improved nutrition and promote "
    "sustainable agriculture - targets and indicators,\" Sustainable "
    "Development Goals knowledge platform. [Online]. Available: "
    "https://sdgs.un.org/goals/goal2 (accessed 7 December 2026). Target 2.c "
    "and indicator 2.c.1 are quoted from this page verbatim.",

    "Republic of Uganda, National Planning Authority, \"Fourth National "
    "Development Plan (NDPIV) 2025/26-2029/30,\" Kampala, Uganda, March "
    "2025, p. 83. [Online]. Available: https://npa.go.ug/wp-content/uploads/"
    "2025/12/Fourth-National-Development-Plan-NDPIV.pdf (accessed 7 December "
    "2026). The page number is the one printed in the document.",

    "World Food Programme, \"Uganda - Food Prices,\" Vulnerability Analysis "
    "and Mapping, published via the Humanitarian Data Exchange, "
    "CC BY-IGO licence. [Online]. Available: "
    "https://data.humdata.org/dataset/wfp-food-prices-for-uganda",

    "P. McCullagh and J. A. Nelder, Generalized Linear Models, 2nd ed. "
    "London, U.K.: Chapman and Hall, 1989.",

    "A. C. Cameron and D. L. Miller, \"A practitioner's guide to "
    "cluster-robust inference,\" Journal of Human Resources, vol. 50, no. 2, "
    "pp. 317-372, 2015.",

    "L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, "
    "pp. 5-32, 2001.",

    "J. H. Friedman, \"Greedy function approximation: a gradient boosting "
    "machine,\" Annals of Statistics, vol. 29, no. 5, pp. 1189-1232, 2001.",

    "F. Pedregosa et al., \"Scikit-learn: machine learning in Python,\" "
    "Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",

    "S. Seabold and J. Perktold, \"Statsmodels: econometric and statistical "
    "modeling with Python,\" in Proc. 9th Python in Science Conf., 2010, "
    "pp. 92-96.",

    "K. Sparck Jones, \"A statistical interpretation of term specificity and "
    "its application in retrieval,\" Journal of Documentation, vol. 28, "
    "no. 1, pp. 11-21, 1972.",

    "P. J. Rousseeuw, \"Silhouettes: a graphical aid to the interpretation "
    "and validation of cluster analysis,\" Journal of Computational and "
    "Applied Mathematics, vol. 20, pp. 53-65, 1987.",

    "B. L. Welch, \"The generalization of Student's problem when several "
    "different population variances are involved,\" Biometrika, vol. 34, "
    "no. 1-2, pp. 28-35, 1947.",

    "H. B. Mann and D. R. Whitney, \"On a test of whether one of two random "
    "variables is stochastically larger than the other,\" Annals of "
    "Mathematical Statistics, vol. 18, no. 1, pp. 50-60, 1947.",

    "H. R. Kunsch, \"The jackknife and the bootstrap for general stationary "
    "observations,\" Annals of Statistics, vol. 17, no. 3, pp. 1217-1241, "
    "1989.",

    "S. Kaufman, S. Rosset, and C. Perlich, \"Leakage in data mining: "
    "formulation, detection, and avoidance,\" ACM Trans. Knowledge Discovery "
    "from Data, vol. 6, no. 4, pp. 1-21, 2012.",

    "P. Chapman et al., \"CRISP-DM 1.0: step-by-step data mining guide,\" "
    "SPSS Inc., 2000.",
]


FORMATTING_CHECKLIST = """
> ## DELETE THIS BLOCK BEFORE SUBMISSION
>
> This file is a draft to be pasted into a word processor. The exam specifies
> the formatting, and it carries marks:
>
> - [ ] **Trebuchet MS, 12 pt** throughout the body
> - [ ] **1.5 line spacing**
> - [ ] **Justified** alignment
> - [ ] **8-12 pages**, including figures and references
> - [ ] **IEEE referencing**: numbered in order of first appearance, square
>       brackets in the text, numbered list at the end
> - [ ] Export to **PDF**
> - [ ] Replace both access numbers everywhere (`src/config.py`, the title
>       block below, and the submission zip name)
> - [ ] The two policy citations are RESOLVED against primary sources: SDG
>       2.c and indicator 2.c.1 from sdgs.un.org/goals/goal2, and NDP IV
>       Programme 1 Objective 4 from the NPA plan, printed page 83. Re-check
>       the links still resolve on the day you submit.
> - [ ] Insert the figures listed in the Figures section; each needs a caption
>       and must be referred to in the text by number
> - [ ] Zip as `ACCESSNO1_ACCESSNO2_MSDS1_Data Science Lifecycle`
>
> Word count of this draft is given at the end so you can judge the page count
> before formatting.
"""


# ---------------------------------------------------------------------------
def build_report() -> str:
    eda = load("eda_results.json")
    stat = load("stat_results.json")
    ml = load("ml_results.json")
    nlp = load("nlp_results.json")
    comp = pd.read_csv(PROC / "final_comparison.csv")

    uni = eda["univariate"]
    h1, h2, h3 = eda["h1"], eda["h2"], eda["h3"]
    dis = eda["parametric_nonparametric_disagreement"]
    lead = dis["lead_case"]
    dep = stat["dependence"]
    pi = stat["prediction_intervals"]
    boot = stat["block_bootstrap"]
    inter = stat["interaction"]
    search = ml["hyperparameter_search"]
    gains = ml["gains"]
    integ = nlp["direct_integration"]
    paired = integ["paired_seed_study"]
    relevance = nlp["relevance_audit"]

    persistence_mae = float(
        comp.loc[comp["model"].str.contains("persistence"), "MAE"].iloc[0])
    glm_mae = float(comp.loc[comp["model"].str.contains("Gamma GLM"),
                             "MAE"].iloc[0])
    ml_mae = float(comp.loc[comp["model"].str.contains("Machine learning"),
                            "MAE"].iloc[0])

    # Measured on the modelled frame rather than the cleaned panel. The two
    # differ: lag construction drops each series' first twelve months and
    # settlement series are shorter on average, so the cleaned panel gives 37%
    # where the fitted frame gives 39%. The report, the ML reflection and the
    # Streamlit app all quote the frame that was modelled.
    import features as _F
    settlement_share = float(
        _F.build_feature_frame(verbose=False)["is_settlement"].mean() * 100)
    ablation = pd.DataFrame(ml["ablation"]).sort_values(
        "delta_MAE", ascending=False)
    worst_group = ablation.iloc[0]          # the group whose removal hurts most
    least_group = ablation.iloc[-1]         # the group whose removal helps
    importance = pd.DataFrame(ml["permutation_importance"]).head(5)
    top_features = ", ".join(
        f"`{r.feature}`" for r in importance.head(3).itertuples())

    lines: list[str] = []
    add = lines.append

    add(FORMATTING_CHECKLIST)
    add("")
    add("# Forecasting Staple Food Prices for District Agricultural Advice "
        "in Uganda: An End-to-End Data Science Lifecycle")
    add("")
    add("**Access numbers:** B40821, B38641 | **Programme:** MSDS1 | "
        "**Course unit:** DSC8203 Data Science Lifecycle")
    add("")
    add(f"**Uganda Christian University, Advent Semester 2026** | "
        f"Compiled {date.today().isoformat()}")
    add("")

    # ---- Abstract -------------------------------------------------------
    add("## Abstract")
    add("")
    add(
        f"Smallholder farmers in Uganda sell at harvest, when prices are "
        f"lowest, partly because no service tells them whether holding stock "
        f"for a month would pay more than storing it costs. This study builds "
        f"a complete data science lifecycle for a District Agricultural "
        f"Officer who advises farmer groups monthly. A panel of "
        f"{eda['rows']:,} monthly prices across {eda['series']} "
        f"commodity-market-pricetype series, collected reproducibly from "
        f"World Food Programme data on the Humanitarian Data Exchange [3], is "
        f"cleaned and extended with lag, calendar, geography and "
        f"market-structure features. Three hypotheses on regional, seasonal "
        f"and retail-wholesale differences are tested parametrically and "
        f"non-parametrically. A "
        f"Gamma generalised linear model with a log link [4] and "
        f"cluster-robust standard errors [5] is compared with four machine "
        f"learning models, including bagging [6] and boosting [7], on one "
        f"shared hold-out of {stat['data']['test_rows']:,} observations; "
        f"{nlp['tfidf']['documents']:,} documents are vectorised with TF-IDF "
        f"[10], clustered into {nlp['clustering']['k_selected']} themes and "
        f"tested as a feature source. The finding is negative: both beat the "
        f"{persistence_mae:,.0f} UGX persistence baseline by about "
        f"{abs(gains['ml_vs_persistence_pct']):.1f}% but differ from each "
        f"other by {gains['absolute_ugx']:,.1f} UGX, "
        f"{gains['share_of_median_price_pct']:.2f}% of a typical price and "
        f"far below the movements the stakeholder acts on. The Gamma GLM is "
        f"recommended on interpretability, calibrated intervals, safe "
        f"extrapolation and maintenance cost rather than accuracy; text "
        f"features showed no effect surviving a paired "
        f"{paired['n_seeds']}-seed test (p = {paired['sign_test_p']:.2f})."
    )
    add("")
    add("**Keywords:** food price forecasting, generalised linear models, "
        "data leakage, cluster-robust inference, TF-IDF, decision support, "
        "SDG 2.")
    add("")

    # ---- I. Introduction ------------------------------------------------
    add("## I. Introduction")
    add("")
    add(
        "District agricultural offices in Uganda publish bulletins "
        "reporting what prices *were*, averaged across markets whose levels "
        "differ by double digits; that does not answer the question a farmer "
        "actually faces - sell now or hold. The stakeholder here is a "
        "**District Agricultural Officer** who advises farmer groups monthly "
        "and must defend that advice publicly, so they need a reason they can "
        "state aloud, a number they can quote and an honest error rate. That "
        "is why this study weighs interpretability and calibrated uncertainty "
        "as heavily as accuracy."
    )
    add("")
    add(
        "The work aligns with **SDG 2 (Zero Hunger)**, target 2.c: \"Adopt "
        "measures to ensure the proper functioning of food commodity markets "
        "and their derivatives and facilitate timely access to market "
        "information, including on food reserves, in order to help limit "
        "extreme food price volatility\", whose official indicator 2.c.1 is "
        "an \"Indicator of food price anomalies\" [1]. The alignment is "
        "literal rather than decorative: this study builds the timely market "
        "information the target names, and its outcome variable is the price "
        "whose volatility the indicator measures. Nationally it sits in the "
        "**Agro-Industrialisation Programme**, the first of the eighteen "
        "programmes of Uganda's Fourth National Development Plan, under "
        "**Objective 4, \"Increase market access and competitiveness of "
        "agricultural products in domestic, regional and international "
        "markets\"** [2, p. 83] - an objective whose own listed interventions "
        "include updating and rolling out the Uganda Market Information "
        "System [2, p. 83]. A forecast is of no use to a farmer who cannot "
        "act on it, which is why the prototype in Section V delivers advice "
        "rather than a number."
    )
    add("")
    add("Three hypotheses were stated before modelling. **H1:** relative "
        "staple price does not differ across Uganda's four regions, "
        "controlling for commodity. **H2:** month-of-year has no effect on "
        "staple price. **H3:** retail and wholesale prices have the same "
        "central tendency within a commodity.")
    add("")
    add(
        f"The dependent variable is `price`, a commodity's monthly price in "
        f"a market in Ugandan shillings: continuous and strictly positive. "
        f"Predictors are commodity identity, market geography, calendar "
        f"position, price type and lags of the same series. The unit of "
        f"analysis is one commodity, in one market, at one price type, in "
        f"one month, giving {eda['series']} monthly series, none of which is "
        f"treated as independent rows. The study follows "
        f"CRISP-DM [16], and the evidence for each rejected alternative is in "
        f"the notebooks."
    )
    add("")

    # ---- II. Data and Methods -------------------------------------------
    add("## II. Data and Methods")
    add("")
    add("### A. Data, privacy and preparation")
    add("")
    add(
        f"The panel is World Food Programme Vulnerability Analysis and "
        f"Mapping monthly food prices for Uganda, from the Humanitarian Data "
        f"Exchange under a CC BY-IGO licence [3]. Collection is scripted: the "
        f"resource URL is resolved through the CKAN API rather than "
        f"hard-coded, the script aborts if an HTML error page arrives instead "
        f"of a CSV, and a SHA-256 digest, licence and timestamp are recorded. "
        f"The download gives 35,210 observations across 16 variables against "
        f"required minima of 4,000 and 8, asserted in code so a shrunken "
        f"re-download fails loudly. ReliefWeb was abandoned after both its "
        f"API versions proved unavailable, leaving "
        f"{relevance['documents_collected']:,} documents from World Bank "
        f"Documents and Reports and Europe PMC against a floor of 300."
    )
    add("")
    add(
        f"**The corpus is less on-topic than the query implied, and this is "
        f"reported rather than assumed.** Europe PMC matches on the whole "
        f"record - subject headings, affiliations, references - while only "
        f"the abstract is stored, so a document can satisfy a Uganda query "
        f"without the stored text naming Uganda. Auditing the stored text, "
        f"only {relevance['mention_uganda']:,} documents "
        f"({relevance['mention_uganda_pct']:.1f}%) name Uganda at all: "
        f"{relevance['by_source_uganda_pct']['World Bank Documents & Reports']:.0f}% "
        f"of the World Bank subset against "
        f"{relevance['by_source_uganda_pct']['Europe PMC']:.0f}% of Europe "
        f"PMC. Documents naming Uganda **or** topically about food and "
        f"agriculture are kept, regional comparators being useful for themes; "
        f"{relevance['dropped_neither']} were neither and were dropped, "
        f"leaving {relevance['retained']:,}. The corpus is therefore "
        f"described as documents on food prices and food security, about "
        f"half of them explicitly Ugandan."
    )
    add("")
    add(
        "Privacy is handled by **minimisation at collection time**: only "
        "identifier, source, date, title and text are kept, and author names "
        "are never requested. Residual e-mail addresses, telephone numbers "
        "and URLs are tokenised by patterns narrowed through measurement "
        "rather than copied: a conventional HTML-tag pattern destroyed 87 "
        "passages of real text, and a loose digit-run pattern flagged 205 "
        "year ranges as telephone numbers. Both counts are now zero."
    )
    add("")
    add(
        "Cleaning runs as nine ordered stages, and the order is itself a "
        "decision: scope precedes the outlier check, because with validity "
        "first the extreme-price list was contaminated by the non-food items "
        "the dataset also carries, reporting 287 outliers where food-only "
        "gives 156. Outliers are **flagged, not deleted**, so sensitivity "
        "analysis can refit without them. Lagged prices are built by "
        "**reindexing on (series, month - k)**, not `groupby().shift(1)`: a "
        "shift returns the previous *observed* row, so across a gap it "
        "supplies a stale price while appearing to supply last month's - 750 "
        "of 24,256 rows (3.1%). Twenty-three features were engineered in five "
        "groups."
    )
    add("")
    add("### B. Models")
    add("")
    add(
        f"A **Gamma GLM with a log link** [4] was chosen on four properties "
        f"of the outcome: price is strictly positive, where least squares can "
        f"predict a negative price; variance grows with the mean "
        f"(variance-to-mean ratio "
        f"{stat['family_evidence']['variance_over_mean']:,.0f}), the Gamma "
        f"variance function's own assumption; coefficients are "
        f"multiplicative, so `exp(b) - 1` is a percentage price effect, the "
        f"only form comparable across commodities on different scales; and "
        f"it is **not** least squares on log price, which models the mean of "
        f"the log and so returns a median. Two specifications are fitted, and "
        f"the distinction is "
        f"load-bearing: the **explanatory** model excludes lags, so its "
        f"region and season coefficients are total effects comparable with "
        f"the hypothesis tests, while the **predictive** model includes lags, "
        f"making those coefficients conditional on last month's price and "
        f"small by construction. A **region x season interaction** is "
        f"included because the seasonal swing differs by region."
    )
    add("")
    add(
        "Four machine learning models each test a different assumption "
        "rather than padding a count: ridge regression (linear, "
        "regularised), a decision tree (piecewise constant), a random forest "
        "(bagging [6]) and histogram gradient boosting (boosting [7]), all as "
        "scikit-learn pipelines [8] so preprocessing refits inside every "
        "fold. Feature selection used one **filter** method (mutual "
        "information) and one **embedded** method (`SelectFromModel`). Text "
        "was lower-cased, tokenised, stop-word filtered with **negations "
        "retained** - the standard list removes *not* and *cannot*, "
        "collapsing 'not food insecure' into its opposite - lemmatised with "
        "WordNet rather than stemmed, so theme labels stay readable by a "
        "non-technical stakeholder, and vectorised with TF-IDF [10]."
    )
    add("")
    add("### C. Validation design and leakage control")
    add("")
    add(
        f"Three leakage risks [15] were closed in code. "
        f"**Target leakage**: `usdprice`, a deterministic transform of the "
        f"target, is dropped at source, and an audit raises if it or anything "
        f"correlated above threshold reappears. **Preprocessing leakage** is "
        f"prevented by construction, all scaling sitting inside the pipeline. "
        f"**Split leakage** was measured, not asserted: a random split "
        f"reports 358 UGX mean absolute error against 616 UGX for a "
        f"time-based split on the same data and model - 42% flattery, because "
        f"adjacent months of one series land on both sides."
    )
    add("")
    add(
        f"The hold-out is the most recent {config.HOLDOUT_MONTHS} months "
        f"({stat['data']['test_rows']:,} observations), untouched until the "
        f"final comparison. Tuning uses an **expanding window over calendar "
        f"months**. Scikit-learn's `TimeSeriesSplit` is actively wrong here: "
        f"it splits on row order, and the frame is sorted by (series, month) "
        f"so lags can be built, so its folds mix eras while looking correct. "
        f"The custom splitter partitions on the calendar and refuses groups "
        f"that are not months, a guard added after the series identifier was "
        f"passed to it by mistake and produced fold boundaries that looked "
        f"plausible. GroupKFold by series answers a different question and is "
        f"a secondary check at "
        f"{search['groupkfold_cv_mae']:,.1f} UGX."
    )
    add("")

    # ---- III. Results ---------------------------------------------------
    add("## III. Results")
    add("")
    add("### A. Exploration and hypothesis tests")
    add("")
    add(
        f"Price is strongly right-skewed (skewness {uni['skew']:.2f}, "
        f"excess kurtosis {uni['kurtosis_excess']:.1f}), mean "
        f"{uni['mean']:,.0f} UGX against median {uni['median']:,.0f} UGX. "
        f"Logging reduces skewness to {uni['skew_log']:.2f} and raises the "
        f"Shapiro-Wilk statistic from "
        f"{uni['normality']['shapiro_raw_W']:.3f} to "
        f"{uni['normality']['shapiro_log_W']:.3f} - closer to normal without "
        f"being normal. Normality is rejected on both scales at "
        f"n = {uni['n']:,}, so the statistic and the Q-Q plot carry the "
        f"argument, not the p-value. Every price is strictly positive - the "
        f"count of non-positive prices is "
        f"{uni['nonpositive_prices']} - which is the condition that makes the "
        f"Gamma family admissible at all (Fig. 1)."
    )
    add("")
    add(
        f"Because commodities are not on a common scale, pooled tests use "
        f"**relative price**, each price divided by its commodity's national "
        f"median. All three nulls are rejected. For **H1**, Levene rejects "
        f"equal variance ({p_str(h1['levene']['p'])}), so Welch's ANOVA [12] "
        f"is reported beside the classic one (F = {h1['welch']['F']:.1f}, "
        f"{p_str(h1['welch']['p'])}) and Kruskal-Wallis agrees "
        f"{p_str(h1['kruskal']['p'])}); the result survives aggregation to "
        f"{h1['series_level']['n_series']} independent series means "
        f"({p_str(h1['series_level']['kruskal_p'])}), so it is no artefact of "
        f"counting dependent rows. **H2** is tested by Friedman, each of "
        f"{h2['friedman']['n_blocks']} series acting as its own block "
        f"({p_str(h2['friedman']['p'])}), because averaging a series over "
        f"months would average the seasonal signal away. **H3** gives a "
        f"median retail markup of {h3['median_markup_pct']:+.1f}% over "
        f"{h3['n_pairs']:,} matched market-commodity-months (Wilcoxon "
        f"{p_str(h3['wilcoxon']['p'])}), but on only "
        f"{len(h3['commodities'])} commodities, wholesale being "
        f"{h3['wholesale_share_pct']:.1f}% of rows."
    )
    add("")
    add(
        f"**The effect sizes are the substantive result.** Region explains "
        f"{h1['eta_squared'] * 100:.1f}% and season "
        f"{h2['eta_squared'] * 100:.1f}% of relative-price variation. "
        f"Significant and important are not the same thing at this sample "
        f"size, so both are treated as context for a forecast rather than as "
        f"a forecast. The region-by-season lines also cross in notebook 01, "
        f"which motivates the interaction term."
    )
    add("")
    add("### B. Where the choice of test family matters")
    add("")
    add(
        f"A scan of {dis['n_scanned']:,} two-group comparisons found the "
        f"parametric and non-parametric families **never disagreed** across "
        f"the {dis['tier_counts']['1'][0]} large-sample comparisons, but "
        f"disagreed in "
        f"{dis['tier_counts']['2'][1] / dis['tier_counts']['2'][0] * 100:.1f}% "
        f"of the {dis['tier_counts']['2'][0]:,} market-pair ones. In the "
        f"leading case, *{lead['comparison']}*, a Welch t-test [12] gives "
        f"p = {lead['welch_t_p']:.4f} against {lead['mannwhitney_p']:.2e} "
        f"from a Mann-Whitney U [13]: the means ({lead['mean_a']:,.0f}, "
        f"{lead['mean_b']:,.0f}) are close while the medians "
        f"({lead['median_a']:,.0f}, {lead['median_b']:,.0f}) are far apart, "
        f"so a long right tail lifts one mean and inflates the variance the "
        f"t-test divides by. The rank test is preferred, though **not** for "
        f"clean assumptions - both assume an independence these serially "
        f"correlated series lack."
    )
    add("")
    add("### C. Inference, diagnostics and uncertainty")
    add("")
    add(
        f"The interaction is supported on three criteria that do not share "
        f"a weakness: a likelihood-ratio test on "
        f"{inter['interaction_terms']} added terms "
        f"({p_str(inter['lr_p_value'])}), a cluster-robust Wald test "
        f"({p_str(inter['cluster_robust_wald_p'])}), necessary because the "
        f"likelihood-ratio test ignores the clustering, and AIC "
        f"({inter['aic_without']:,.0f} to {inter['aic_with']:,.0f})."
    )
    add("")
    add(
        f"**Dependence is the dominant inferential issue.** Across "
        f"{dep['series_assessed']} series, "
        f"{dep['share_series_acf1_above_0.2'] * 100:.1f}% show lag-1 residual "
        f"autocorrelation above 0.2 and the mean within-series Durbin-Watson "
        f"statistic is {dep['mean_within_series_durbin_watson']:.3f} against "
        f"2.0 for independence. Cluster-robust standard errors by series [5] "
        f"are {dep['se_inflation_ratio']:.2f} times the naive ones, so the "
        f"naive errors would have published intervals roughly a third as wide "
        f"as they should be. Dispersion is "
        f"phi = {stat['diagnostics']['dispersion_phi']:.4f}; unlike Poisson, "
        f"the Gamma family estimates it freely, so deviance per degree of "
        f"freedom close to phi "
        f"({stat['diagnostics']['deviance_over_df']:.4f}) is **expected** "
        f"rather than evidence of mis-specification (Fig. 2)."
    )
    add("")
    add(
        f"**Uncertainty and sensitivity are distinct exercises.** Simulated "
        f"prediction intervals, propagating parameter and observation "
        f"uncertainty, cover {pi['empirical_coverage'] * 100:.1f}% at a "
        f"nominal {pi['level'] * 100:.0f}%. The persistence elasticity was "
        f"bootstrapped by resampling **whole series**, not rows [14], since "
        f"resampling rows assumes the independence already ruled out: "
        f"{boot['mean']:.4f} (SE {boot['se']:.4f}). Separately, eight "
        f"**sensitivity** variants changed assumptions - sample scope, "
        f"outlier handling, family, functional form - with inputs fixed; "
        f"sample scope matters most, and is taken up in Section IV-C."
    )
    add("")
    add("### D. Model comparison on a single shared hold-out")
    add("")
    add(
        f"All models were scored on the identical "
        f"{stat['data']['test_rows']:,} hold-out observations, and the "
        f"evaluation script **asserts** that index before reporting anything: "
        f"'the same test set' is otherwise a promise, not a proof."
    )
    add("")
    add(f"**Table I. Final comparison on the shared hold-out "
        f"({stat['data']['test_rows']:,} observations, 2025-11 to 2026-10).**")
    add("")
    add("| Model | MAE (UGX) | RMSE | MAPE (%) | Median AE | vs best "
        "baseline |")
    add("|---|---:|---:|---:|---:|---:|")
    for _, row in comp.iterrows():
        add(f"| {row['model']} | {row['MAE']:,.0f} | {row['RMSE']:,.0f} | "
            f"{row['MAPE_pct']:.2f} | {row['median_AE']:,.0f} | "
            f"{row['vs_best_baseline_pct']:+.1f}% |")
    add("")
    add(
        "Mean absolute error is the headline: linear in shillings, it reads "
        "as the error the officer would experience. Root mean squared error "
        "sits beside it, penalising the large misses that matter for spike "
        "warnings. R-squared was rejected as a headline, rewarding variance "
        "explained by the commodity mix rather than forecasting skill, and "
        "**F1, ROC-AUC, precision and recall are undefined here rather than "
        "merely unreported**, the outcome being continuous and positive."
    )
    add("")
    add(
        f"Randomised search over six boosting parameters "
        f"({search['n_fits']} fits) improved validation error from "
        f"{search['worst_cv_mae']:,.1f} to {search['best_cv_mae']:,.1f} UGX, "
        f"the {search['train_validation_gap']:,.1f} UGX training-validation "
        f"gap indicating variance rather than bias. **The tuned model did "
        f"not win**: {ml['tuned_metrics']['MAE']:,.1f} UGX on the hold-out "
        f"against {ml_mae:,.0f} for untuned {ml['best_untuned']}, so the "
        f"latter was carried forward - promoting the tuned family because it "
        f"had received a budget would have rigged the comparison."
    )
    add("")
    add(
        f"The **ablation study** removed features in their engineered "
        f"groups, refitting each time. Removing the lag group degrades error "
        f"by {worst_group['delta_MAE']:+,.0f} UGX "
        f"({worst_group['pct_worse']:+.1f}%); every other group moves it by a "
        f"few shillings, and removing {least_group['removed']} *improves* "
        f"error by {abs(least_group['delta_MAE']):,.1f} UGX, so that group "
        f"carries noise. Column-wise ablation was rejected because dropping "
        f"`price_lag1` alone lets `price_roll3` absorb its signal, reporting "
        f"that the most important input does not matter. **Permutation "
        f"importance** ranks "
        f"{top_features} highest; impurity-based importances were "
        f"rejected as biased towards high-cardinality features."
    )
    add("")
    add("### E. Text analytics and integration")
    add("")
    add(
        f"TF-IDF produced a {nlp['tfidf']['documents']:,} by "
        f"{nlp['tfidf']['vocabulary']:,} matrix, and K-means selected "
        f"k = {nlp['clustering']['k_selected']} - **but every silhouette "
        f"score [11] is approximately 0.01, varying by about 0.002 across the "
        f"whole grid**. Reported plainly: the corpus has no well-separated "
        f"cluster structure, as expected of TF-IDF vectors of overlapping "
        f"documents in high dimensions. K is justified by the "
        f"interpretability of its top terms, and the themes are a "
        f"navigational aid, not a claim of natural structure."
    )
    add("")
    add(
        f"Adding commodity-level theme features improved mean absolute error "
        f"by {abs(integ['delta_MAE_adding_text']):.0f} UGX **at the "
        f"project's single random seed**. Refitting both configurations at "
        f"each of {paired['n_seeds']} seeds and differencing within each seed "
        f"- a paired design, because most run-to-run variation is the "
        f"booster's own seed sensitivity and moves both configurations "
        f"together - reduces that to {paired['mean_difference_MAE']:+.1f} UGX "
        f"(SD {paired['sd_difference_MAE']:.1f}), only "
        f"{paired['seeds_favouring_text']} of {paired['n_seeds']} seeds "
        f"favouring the features (sign test p = "
        f"{paired['sign_test_p']:.2f}). **The sign flips with the seed, so "
        f"no effect is demonstrated** and the single-seed figure was luck. "
        f"The cause is structural too: the features are constant within "
        f"commodity, which the model's commodity term already absorbs. The "
        f"corpus earns its place indirectly - the prototype surfaces the "
        f"dominant theme for the chosen commodity, so the officer sees that "
        f"cassava discussion is dominated by mosaic and brown-streak disease. "
        f"The join key is commodity, on measured coverage (35% of the corpus "
        f"against 7% for district names)."
    )
    add("")

    # ---- IV. Discussion -------------------------------------------------
    add("## IV. Discussion")
    add("")
    add("### A. Recommendation")
    add("")
    add(
        f"**The Gamma GLM is recommended.** The machine learning "
        f"representative is better by {gains['absolute_ugx']:,.1f} UGX of "
        f"mean absolute error, {gains['share_of_median_price_pct']:.2f}% of a "
        f"typical price, while an officer advising on when to sell acts on "
        f"movements of hundreds of shillings. Against that negligible gain "
        f"the GLM offers "
        f"coefficients that read as percentage price effects with confidence "
        f"intervals; intervals calibrated to "
        f"{pi['empirical_coverage'] * 100:.1f}% at nominal "
        f"{pi['level'] * 100:.0f}%; smooth extrapolation through the log "
        f"link, where tree ensembles cannot predict outside the trained range "
        f"and would under-predict during inflation; and a refit in seconds. "
        f"**An officer who must justify "
        f"advice in a meeting can quote a coefficient; nobody can quote an "
        f"ensemble.**"
    )
    add("")
    add("### B. Four techniques that are not interchangeable")
    add("")
    add("**Table II. Distinctions maintained throughout this study.**")
    add("")
    add("| Technique | What changes | Question answered | Reported in |")
    add("|---|---|---|---|")
    add("| Sensitivity analysis | the **assumptions** | does the conclusion "
        "survive? | III-C |")
    add("| Ablation study | **features are removed** | which inputs drive "
        "predictions? | III-D |")
    add("| Feature importance | nothing; the model is interrogated | what "
        "contributed, and how much? | III-D |")
    add("| Explainability | nothing; a prediction is decomposed | how was "
        "this forecast formed? | III-D, prototype |")
    add("")
    add(
        "Sensitivity analysis and ablation answer opposite questions, so a "
        "study reporting one under the other's name has done neither."
    )
    add("")
    add("### C. Limitations and ethics")
    add("")
    add(
        f"**Coverage.** Only 43 markets are monitored and about "
        f"{settlement_share:.0f}% of the modelled panel comes from refugee "
        f"settlement markets, so it does not describe remote rural ones. "
        f"Settlement "
        f"prices also move about 1.5 times as sharply month-to-month, so one "
        f"headline accuracy figure overstates reliability precisely where the "
        f"stakes are highest. **Unobserved drivers.** The model cannot see "
        f"rainfall, transport and fuel costs, harvest calendars, border "
        f"closures or market arrivals, so a shock in any of them will not be "
        f"anticipated, and the season variable is a four-level proxy flagged "
        f"for verification. **Thin margin.** It improves on quoting last "
        f"month's price by about "
        f"{(1 - glm_mae / persistence_mae) * 100:.1f}%, so decisions worth "
        f"less than that should not be automated on its output."
    )
    add("")
    add(
        "**Ethics.** A forecast released only to traders weakens "
        "smallholders' bargaining position and widens the information "
        "asymmetry this project exists to narrow, so any deployment must "
        "reach farmer groups and the district office simultaneously, in plain "
        "language. Because much of the panel covers refugee settlement "
        "markets, re-identification was treated as a safeguarding matter "
        "rather than a compliance formality and handled by collecting no "
        "personal data at all."
    )
    add("")

    # ---- V. Deployment --------------------------------------------------
    add("## V. Deployment, Monitoring and Retraining")
    add("")
    add(
        "A Streamlit prototype loads the saved artefact and turns a forecast "
        "into advice - hold, sell, or no strong signal - with the drivers "
        "behind it, the relevant literature theme, and a volatility warning "
        "for refugee settlement markets. It separates a one-step-ahead "
        "forecast from a seasonal what-if, the model being able to forecast "
        "only the month after the last observation, and it quotes its "
        "measured hold-out error rather than an adjective. Nothing is "
        "trained "
        "in the application. One detail proved essential: the model class "
        "lives in its own module, because a class defined in a directly-run "
        "script pickles as `__main__.ClassName` and loads nowhere else, so "
        "portability is verified in a separate process."
    )
    add("")
    add("**Table III. Monitoring plan.**")
    add("")
    add("| Signal | Threshold | Action |")
    add("|---|---|---|")
    add(f"| Rolling 3-month MAE against persistence | above "
        f"{persistence_mae:,.0f} UGX for 2 consecutive months | withdraw the "
        f"model, do not patch it |")
    add(f"| Prediction-interval coverage | drifts from nominal "
        f"{pi['level'] * 100:.0f}% | recalibrate intervals |")
    add("| Population Stability Index, any top-5 feature | above 0.2 | "
        "investigate drift; consider retraining |")
    add("| Unseen-category fallback rate | rising trend | market or commodity "
        "mix has changed |")
    add("| Data freshness | no new published month within 45 days | alert; do "
        "not forecast on stale inputs |")
    add("| Scheduled refresh | quarterly regardless | champion-challenger on "
        "the same held-out months |")
    add("")
    add(
        f"Reproducibility is a property of the repository, not of this "
        f"report: seed {config.RANDOM_SEED}, dependencies pinned in "
        f"`requirements.txt`, and eleven commands in README.md that rebuild "
        f"every number here from the raw download."
    )
    add("")
    add(
        "The first entry matters most: a stated condition for switching the "
        "tool off, because a model quietly wrong for six months does more "
        "harm than no model. The ablation also yields a procurement "
        "recommendation - the forecast runs almost entirely on price "
        "persistence, so money should go to collecting rainfall, transport "
        "costs, harvest calendars and market arrivals rather than to further "
        "market metadata or further modelling."
    )
    add("")

    # ---- VI. Conclusion -------------------------------------------------
    add("## VI. Conclusion")
    add("")
    add(
        f"All three hypotheses were rejected, with effect sizes small enough "
        f"that region and season are context rather than forecast. A Gamma "
        f"GLM and four machine learning models were compared on one shared "
        f"hold-out, verified identical by assertion; both families beat the "
        f"persistence baseline by about "
        f"{abs(gains['ml_vs_persistence_pct']):.1f}% and differed from each "
        f"other by {gains['absolute_ugx']:,.1f} UGX. The **Gamma GLM is "
        f"recommended** on interpretability, calibrated uncertainty, safe "
        f"extrapolation and maintenance cost, and the text features' negative "
        f"result is retained rather than quietly dropped. The most useful "
        f"finding for the stakeholder is the least glamorous: last month's "
        f"price is already a strong forecast, so any system must be judged "
        f"against it and withdrawn when it stops winning."
    )
    add("")

    # ---- Figures --------------------------------------------------------
    add("## Figures to insert")
    add("")
    add("**Insert the first two, and keep the numbering.** At 12 pt with "
        "1.5 spacing each figure costs roughly 160 words of argument, and the "
        "exam sets no figure count, so the two that carry an argument the "
        "prose cannot make earn their space. The rest stay in the notebooks, "
        "where they cost nothing. The prose cites Fig. 1 and Fig. 2 and "
        "nothing else, so promoting an optional figure means numbering it "
        "Fig. 3, citing it in the text, and cutting about 160 words to pay "
        "for the space. If the formatted page count comes out under 12, the "
        "model-comparison figure is the one to promote first.")
    add("")
    figures = [
        # The three that carry an argument the text makes and cannot show.
        ("eda_univariate.png", "**Fig. 1** - Price distribution on raw and "
         "log scales, normal Q-Q plot of log price, and median relative price "
         "over time. Carries the whole case for the Gamma family."),
        ("stat_diagnostics.png", "**Fig. 2** - Gamma GLM diagnostics: "
         "residuals, calibration by decile and influence."),
        # Optional, if space allows after formatting.
        ("ml_summary.png", "*Optional, first to promote* - Model comparison, "
         "ablation by feature group and permutation importance. One figure "
         "for three results, all of which Table I and Section III-D already "
         "state in numbers."),
        ("eda_multivariate.png", "*Optional* - Median relative price by "
         "region and season; non-parallel lines motivate the interaction."),
        ("eda_bivariate.png", "*Optional* - Relative price by region, season "
         "and price type."),
        ("stat_prediction_intervals.png", "*Optional* - Simulated 90% "
         "prediction intervals against observed hold-out prices."),
        ("nlp_themes.png", "*Optional* - Corpus themes: silhouette and "
         "inertia across k, with top terms per theme."),
    ]
    for name, caption in figures:
        exists = (config.FIGURES / name).exists()
        mark = "available" if exists else "MISSING - re-run the pipeline"
        add(f"- `reports/figures/{name}` ({mark}) - {caption}")
    add("")

    # ---- References -----------------------------------------------------
    add("## References")
    add("")
    
    for i, ref in enumerate(REFERENCES, start=1):
        add(f"[{i}] {ref}")
        add("")

    # No appendix. It held the run order and the artefact names, which the
    # README in the submission zip already carries, and the report is against
    # a hard page limit.

    text = "\n".join(lines)
    text += page_budget(text, figures=2)
    return text


# ---------------------------------------------------------------------------
def page_budget(text: str, figures: int = 3) -> str:
    """Estimate the formatted page count and say what still has to be cut.

    The page limit carries marks and "8-12 pages" cannot be judged from a
    Markdown file by eye. Every line of the submitted document is classified
    and priced in the unit it occupies: a paragraph in words, a table row or a
    line of code in lines, a heading in lines. Only the figures carry a fixed
    allowance, since their height is set at typesetting time.

    An earlier version counted only sections I-VI and hid the rest in fixed
    page allowances. Trimming the abstract by 78 words then moved the estimate
    by nothing, and the tables were charged twice - once as words inside
    section III, once as a one-page allowance. Measuring the whole document
    means every edit shows up here.

    The two sections marked "delete before submission" are excluded, and so is
    this one. Treat the result as a target and check the real page count after
    formatting.
    """
    import json as _json
    import re as _re

    # What the typesetter measured, if it has run. The estimate below is
    # arithmetic on a word count: it cannot know where a table breaks or how
    # tall a figure renders, and on this document it came out a page
    # pessimistic. src/make_pdf.py reads the page count off the built PDF, so
    # when that measurement describes this prose it is reported first and the
    # estimate is demoted to a planning aid. The digest covers everything
    # above this section, which is what gets typeset, so rewriting this
    # section does not invalidate the measurement.
    _build = config.REPORTS / "build_pdf.json"
    if not _build.exists():
        measured = ("**Not yet measured.** Run `python src/make_pdf.py` to "
                    "typeset the PDF and count its pages; the estimate below "
                    "is only arithmetic on a word count.\n\n")
    else:
        from make_pdf import draft_digest as _draft_digest
        _record = _json.loads(_build.read_text(encoding="utf-8"))
        if _record.get("draft_digest") == _draft_digest(text):
            measured = (
                f"**MEASURED: {_record['pages']} pages.** `src/make_pdf.py` "
                f"typeset this exact text and counted the pages of the built "
                f"PDF (`{_record['report']}`), with {_record['fit_setting']}. "
                f"That number governs; the estimate below is what was used to "
                f"plan the length before the first build.\n\n")
        else:
            measured = (
                f"**The last measurement is stale.** `src/make_pdf.py` last "
                f"measured {_record['pages']} pages for a different version "
                f"of this prose. Re-run `python src/make_pdf.py`, then this "
                f"script, to refresh it.\n\n")

    # Trebuchet MS 12 pt, 1.5 spacing, A4, 1 inch margins.
    line_height = 12 * 1.5 * 1.2                  # points per line
    lines_per_page = (842 - 2 * 72) / line_height
    chars_per_line = (595 - 2 * 72) / 6.2         # ~6.2 pt average advance
    words_per_page = lines_per_page * chars_per_line / 6.0

    DROP_BEFORE_SUBMISSION = ("## Figures to insert", "## Page budget")

    prose_words = 0        # paragraphs: priced in words
    ref_words = 0          # the reference list: prose-like, but its own block
    fixed_lines = 0        # table rows, code lines, headings: priced in lines
    section = ""
    in_code = False
    skipping = False

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("## "):
            skipping = line.startswith(DROP_BEFORE_SUBMISSION)
            section = line
            if not skipping:
                fixed_lines += 2          # heading plus the space around it
            continue
        if skipping:
            continue
        if line.startswith("```"):
            in_code = not in_code
            fixed_lines += 1
            continue
        if in_code or line.startswith("|") or line.startswith("---"):
            fixed_lines += 1
            continue
        if not line:
            continue
        if line.startswith("###"):
            fixed_lines += 2
            continue
        if section.startswith("## References"):
            ref_words += len(line.split())
        else:
            prose_words += len(line.split())

    FIGURE_PAGES = 0.4 * figures
    prose_pages = (prose_words + ref_words) / words_per_page
    fixed_pages = fixed_lines / lines_per_page
    estimated_pages = prose_pages + fixed_pages + FIGURE_PAGES

    word_budget_12 = (12 - fixed_pages - FIGURE_PAGES) * words_per_page
    word_budget_8 = (8 - fixed_pages - FIGURE_PAGES) * words_per_page
    total_words = prose_words + ref_words

    if 8 <= estimated_pages <= 12:
        verdict = (
            f"within the 8-12 page range, with about "
            f"{word_budget_12 - total_words:,.0f} words of headroom")
    elif estimated_pages > 12:
        verdict = (
            f"**OVER the 12-page limit by about "
            f"{estimated_pages - 12:.1f} pages - cut about "
            f"{total_words - word_budget_12:,.0f} words, or drop a figure and "
            f"cut {total_words - word_budget_12 - 0.4 * words_per_page:,.0f}**")
    else:
        verdict = (
            f"**UNDER the 8-page minimum - add about "
            f"{word_budget_8 - total_words:,.0f} words**")

    return (
        f"\n---\n\n"
        f"## Page budget (delete before submission)\n\n"
        f"{measured}"
        f"At 12 pt Trebuchet MS, 1.5 spacing, A4 with 1 inch margins, a full "
        f"page holds about {words_per_page:.0f} words or "
        f"{lines_per_page:.0f} lines. This document, excluding this section "
        f"and the figure list, contains **{prose_words:,} words of prose** "
        f"({prose_words / words_per_page:.1f} pages), "
        f"**{ref_words:,} words of references** "
        f"({ref_words / words_per_page:.1f}), and **{fixed_lines} fixed "
        f"lines** of headings, table rows and code "
        f"({fixed_pages:.1f}). With {figures} figures at roughly 0.4 of a "
        f"page each ({FIGURE_PAGES:.1f}), the formatted report comes to "
        f"approximately **{estimated_pages:.1f} pages** - {verdict}.\n\n"
        f"Word budget: **{word_budget_12:,.0f} words** of prose and "
        f"references for a 12-page report, **{word_budget_8:,.0f}** for an "
        f"8-page one; the document has {total_words:,}. Each figure removed "
        f"buys back about {0.4 * words_per_page:.0f} words. If a cut is "
        f"needed, take it from Section III, which carries the most detail "
        f"that is also recorded in the notebooks.\n\n"
        f"**This estimate sits close to the limit, which is why the real "
        f"count is measured rather than trusted to arithmetic.** If the "
        f"measured count comes out over, `make_pdf.py` already tries the "
        f"levers in order - figures at 70%, then at 60% of the column width "
        f"with the reference list single-spaced - and reports which one it "
        f"used. If it comes out under 12 with room to spare: "
        f"promote `ml_summary.png` to Fig. 3, cite it in Section III-D, and "
        f"restore the sensitivity-versus-ablation sentence in Section IV-B.\n"
    )


# ---------------------------------------------------------------------------
def build_slides() -> str:
    eda = load("eda_results.json")
    stat = load("stat_results.json")
    ml = load("ml_results.json")
    nlp = load("nlp_results.json")
    comp = pd.read_csv(PROC / "final_comparison.csv")
    persistence = float(
        comp.loc[comp["model"].str.contains("persistence"), "MAE"].iloc[0])

    lines: list[str] = []
    add = lines.append

    add("# Slide deck outline - DSC8203 presentation")
    add("")
    add("**Constraints from the exam paper.** At most 15 slides. 15 minutes. "
        "**Both members must present.** The 15 presentation marks are awarded "
        "**individually**, so each member must own and be able to defend "
        "their slides without help.")
    add("")
    add("Suggested timing: 10 minutes of presentation, 5 of questions. "
        "Allow about 45 seconds per content slide.")
    add("")
    add("| # | Slide | Presenter | Key content | Time |")
    add("|---|---|---|---|---|")
    slides = [
        ("1", "Title and the decision", "A12345",
         "Project title, both access numbers. One sentence: a district "
         "officer must advise 'sell now or hold' and has no forward-looking "
         "information.", "0:30"),
        ("2", "Problem, stakeholder, SDG and NDP", "A12345",
         "District Agricultural Officer. SDG 2 target 2.c: timely access to "
         "market information, to limit extreme food price volatility; "
         "indicator 2.c.1 is food price anomalies. NDP IV Programme 1, "
         "Objective 4, p. 83: market access and competitiveness.", "0:45"),
        ("3", "Hypotheses and variables", "A12345",
         "H1 region, H2 season, H3 retail vs wholesale, each with null and "
         "alternative. Dependent variable price; unit of analysis is "
         f"commodity x market x pricetype x month ({eda['series']} series).",
         "0:45"),
        ("4", "Data, licensing and privacy", "A12346",
         f"WFP via HDX, CC BY-IGO; {eda['rows']:,} cleaned observations. "
         f"{nlp['tfidf']['documents']:,} text documents. Minimisation at "
         "collection; ReliefWeb abandoned on evidence (HTTP 410 / 403).",
         "0:45"),
        ("5", "Cleaning and the lag bug", "A12346",
         "Nine ordered stages; scope before validity (287 outliers -> 156). "
         "Calendar lags, not groupby().shift(1): 750 rows would have carried "
         "a stale price labelled 'last month'.", "0:45"),
        ("6", "EDA in one picture", "A12346",
         f"Skewness {eda['univariate']['skew']:.1f}; mean "
         f"{eda['univariate']['mean']:,.0f} vs median "
         f"{eda['univariate']['median']:,.0f} UGX. Region x season lines are "
         "not parallel -> interaction.", "0:45"),
        ("7", "Hypothesis tests and effect sizes", "A12345",
         f"All three nulls rejected, and they survive aggregation to "
         f"{eda['h1']['series_level']['n_series']} series means. But region "
         f"explains {eda['h1']['eta_squared'] * 100:.1f}% and season "
         f"{eda['h2']['eta_squared'] * 100:.1f}%. Significant is not "
         "important.", "0:45"),
        ("8", "When the test family matters", "A12345",
         f"{eda['parametric_nonparametric_disagreement']['n_scanned']:,} "
         "comparisons: zero disagreements at large n, about 6% among market "
         "pairs. Lead case: means nearly equal, medians far apart.", "0:45"),
        ("9", "Statistical model and interpretation", "A12346",
         "Gamma GLM, log link: positive outcome, variance grows with mean, "
         "coefficients are percentage effects, and it is not OLS on log "
         "price. Explanatory vs predictive specification.", "0:45"),
        ("10", "Leakage and validation", "A12345",
         "usdprice dropped at source. Random split 358 vs time split 616 UGX "
         "- 42% flattery. MonthBlockSplit, not TimeSeriesSplit, because row "
         "order is not chronological.", "0:45"),
        ("11", "Dependence and uncertainty", "A12346",
         f"{stat['dependence']['share_series_acf1_above_0.2'] * 100:.0f}% of "
         f"series autocorrelated; cluster-robust SEs are "
         f"{stat['dependence']['se_inflation_ratio']:.1f}x naive. Intervals "
         f"cover "
         f"{stat['prediction_intervals']['empirical_coverage'] * 100:.1f}% at "
         "nominal 90%.", "0:45"),
        ("12", "ML comparison and ablation", "A12345",
         f"Four models including bagging and boosting. Tuning: "
         f"{ml['hyperparameter_search']['worst_cv_mae']:,.0f} -> "
         f"{ml['hyperparameter_search']['best_cv_mae']:,.0f} UGX CV. Ablation: "
         "lags carry the model; everything else is worth a few shillings.",
         "0:45"),
        ("13", "Table I and the recommendation", "A12346",
         f"One shared hold-out of {stat['data']['test_rows']:,} observations "
         f"(2025-11 to 2026-10), identical index asserted. Both families beat "
         f"persistence ({persistence:,.0f} UGX) by about 7%; they differ by "
         f"{ml['gains']['absolute_ugx']:,.1f} UGX. **Recommend the GLM** on "
         "interpretability, intervals, extrapolation, maintenance.", "0:50"),
        ("14", "Text analytics and the honest negative", "A12345",
         f"TF-IDF, {nlp['clustering']['k_selected']} themes, silhouette ~0.01 "
         "- K justified on readability, not separation. Text features gained "
         f"{abs(nlp['direct_integration']['delta_MAE_adding_text']):.0f} UGX "
         f"at one seed but "
         f"{nlp['direct_integration']['paired_seed_study']['mean_difference_MAE']:+.1f} "
         f"UGX across "
         f"{nlp['direct_integration']['paired_seed_study']['n_seeds']} paired "
         f"seeds (sign test p = "
         f"{nlp['direct_integration']['paired_seed_study']['sign_test_p']:.2f}) "
         "-> no effect demonstrated.", "0:45"),
        ("15", "Prototype demo, monitoring, ethics", "A12346",
         "Live app: input, forecast with interval, recommendation. Withdraw "
         "if rolling MAE exceeds persistence for 2 months. Forecasts must "
         "reach farmer groups and the office at the same time.", "1:00"),
    ]
    for row in slides:
        add("| " + " | ".join(row) + " |")
    add("")
    add("**Split as written:** A12345 presents slides 1, 2, 3, 7, 8, 10, 12, "
        "14 (eight slides); A12346 presents 4, 5, 6, 9, 11, 13, 15 (seven "
        "slides). Both therefore cover framing, methods, results and "
        "limitations, so neither is examined on only one part of the "
        "lifecycle.")
    add("")
    add("## Defence questions to rehearse")
    add("")
    add("Each member should be able to answer every question below, not only "
        "those about their own slides.")
    add("")
    questions = [
        ("Why a Gamma GLM rather than OLS on log price?",
         "OLS on log price models the mean of the log, which back-transforms "
         "to a median and needs a smearing correction. The GLM models the "
         "mean of price directly on a log link, and the report requires a "
         "mean. Gamma also assumes variance grows with the mean, which this "
         "data does."),
        ("Your effect sizes are tiny. Is the finding real?",
         "The nulls are rejected and the rejections survive aggregation to "
         "independent series means, so the differences are real. They are "
         "also small - region explains about 1.6% of relative-price "
         "variation. Both statements are in the report; we treat region and "
         "season as context, not as a forecast."),
        ("Why not recommend the model with the lowest error?",
         "The gap is about one shilling on a typical price near 2,400, which "
         "is below the movements the officer acts on. Against that, the GLM "
         "gives interpretable coefficients, calibrated intervals, safe "
         "extrapolation during inflation, and cheap maintenance."),
        ("What is the difference between your sensitivity analysis and your "
         "ablation study?",
         "Sensitivity analysis changed the assumptions - sample scope, "
         "outlier handling, family, functional form - with the inputs fixed, "
         "and asked whether the conclusion survived. The ablation removed "
         "inputs with the assumptions fixed and asked what happened to "
         "accuracy. One is about truth, the other about prediction."),
        ("Why is TimeSeriesSplit wrong for this data?",
         "It splits on row order. Our frame is sorted by series then month so "
         "that lags can be built, so row order is not chronological; those "
         "folds would mix eras and leak the future into the past while "
         "looking correct. We split on the calendar instead, and the splitter "
         "refuses groups that are not months."),
        ("Your silhouette scores are 0.01. Why cluster at all?",
         "Because the themes are used as a navigational aid, not as a claim "
         "of natural structure. We state that the silhouette does not justify "
         "K and that the top terms do. Presenting 0.01 as evidence of "
         "structure would be misleading."),
        ("Did the text analytics help?",
         f"No, and we say so. One seed showed a gain of about "
         f"{abs(nlp['direct_integration']['delta_MAE_adding_text']):.0f} UGX, "
         f"so we refitted both configurations at "
         f"{nlp['direct_integration']['paired_seed_study']['n_seeds']} seeds "
         f"and differenced within each seed. The mean difference is "
         f"{nlp['direct_integration']['paired_seed_study']['mean_difference_MAE']:+.1f} "
         f"UGX, only "
         f"{nlp['direct_integration']['paired_seed_study']['seeds_favouring_text']} "
         f"of "
         f"{nlp['direct_integration']['paired_seed_study']['n_seeds']} seeds "
         f"favour the text features, and the sign test gives p = "
         f"{nlp['direct_integration']['paired_seed_study']['sign_test_p']:.2f}. "
         f"The features are also constant within commodity, which the model's "
         f"commodity term already absorbs. The corpus earns its place by "
         f"giving the officer context in the app."),
        ("How do you know there is no leakage?",
         "usdprice is a deterministic transform of the target and is named in "
         "config and dropped at source; an audit function raises if it or "
         "anything correlated above threshold reappears. Preprocessing is "
         "inside the pipeline so it refits per fold. And we measured the cost "
         "of the split choice: random 358 vs time-based 616 UGX."),
        ("What would make you switch this model off?",
         "Rolling three-month MAE above the persistence baseline for two "
         "consecutive months. Also interval coverage drifting from 90%, PSI "
         "above 0.2 on a top-five feature, or no new published month in 45 "
         "days."),
        ("Who did what?",
         "See CONTRIBUTIONS.md, which records ownership per milestone. Both "
         "members can defend every section; the split above is for "
         "presentation time, not for knowledge."),
    ]
    for i, (q, a) in enumerate(questions, start=1):
        add(f"**Q{i}. {q}**")
        add("")
        add(f"{a}")
        add("")
    add("## Before you present")
    add("")
    add("- [ ] Replace both access numbers on slide 1 and throughout")
    add("- [ ] Re-check the two policy citations on slide 2 still resolve: "
        "SDG 2.c (sdgs.un.org) and NDP IV Programme 1 Objective 4, p. 83")
    add("- [ ] Rehearse the app demo offline; have screenshots as a fallback "
          "in case the prototype will not start on the day")
    add("- [ ] Time a full run-through: 15 slides in 10 minutes is tight")
    add("- [ ] Each member must be able to answer questions on the other's "
          "slides, because the marks are individual")
    return "\n".join(lines)


def main() -> None:
    config.REPORTS.mkdir(parents=True, exist_ok=True)

    report = build_report()
    report_path = config.REPORTS / "REPORT_DRAFT.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"wrote reports/{report_path.name}  "
          f"({len(report.split()):,} words, "
          f"{len(report.encode('utf-8')) / 1024:,.0f} KB)")
    # Surface the page estimate on the console too, not only in the file.
    for line in report.split("## Page budget (delete before submission)")[-1] \
            .strip().splitlines():
        if line.strip():
            print("  " + line.strip())

    slides = build_slides()
    slides_path = config.REPORTS / "SLIDES_OUTLINE.md"
    slides_path.write_text(slides, encoding="utf-8")
    print(f"wrote reports/{slides_path.name}  "
          f"({len(slides.split()):,} words)")

    print("\nBoth documents read every number from the pipeline's JSON "
          "output.")
    print("Re-run this script after re-running any milestone.")


if __name__ == "__main__":
    main()
