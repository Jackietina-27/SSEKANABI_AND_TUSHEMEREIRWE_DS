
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


# Forecasting Staple Food Prices for District Agricultural Advice in Uganda: An End-to-End Data Science Lifecycle

**Access numbers:** B40821, B38641 | **Programme:** MSDS1 | **Course unit:** DSC8203 Data Science Lifecycle

**Uganda Christian University, Advent Semester 2026** | Compiled 2026-12-10

## Abstract

Smallholder farmers in Uganda sell at harvest, when prices are lowest, partly because no service tells them whether holding stock for a month would pay more than storing it costs. This study builds a complete data science lifecycle for a District Agricultural Officer who advises farmer groups monthly. A panel of 26,537 monthly prices across 360 commodity-market-pricetype series, collected reproducibly from World Food Programme data on the Humanitarian Data Exchange [3], is cleaned and extended with lag, calendar, geography and market-structure features. Three hypotheses on regional, seasonal and retail-wholesale differences are tested parametrically and non-parametrically. A Gamma generalised linear model with a log link [4] and cluster-robust standard errors [5] is compared with four machine learning models, including bagging [6] and boosting [7], on one shared hold-out of 2,260 observations; 797 documents are vectorised with TF-IDF [10], clustered into 8 themes and tested as a feature source. The finding is negative: both beat the 633 UGX persistence baseline by about 7.4% but differ from each other by 1.3 UGX, 0.05% of a typical price and far below the movements the stakeholder acts on. The Gamma GLM is recommended on interpretability, calibrated intervals, safe extrapolation and maintenance cost rather than accuracy; text features showed no effect surviving a paired 8-seed test (p = 1.00).

**Keywords:** food price forecasting, generalised linear models, data leakage, cluster-robust inference, TF-IDF, decision support, SDG 2.

## I. Introduction

District agricultural offices in Uganda publish bulletins reporting what prices *were*, averaged across markets whose levels differ by double digits; that does not answer the question a farmer actually faces - sell now or hold. The stakeholder here is a **District Agricultural Officer** who advises farmer groups monthly and must defend that advice publicly, so they need a reason they can state aloud, a number they can quote and an honest error rate. That is why this study weighs interpretability and calibrated uncertainty as heavily as accuracy.

The work aligns with **SDG 2 (Zero Hunger)**, target 2.c: "Adopt measures to ensure the proper functioning of food commodity markets and their derivatives and facilitate timely access to market information, including on food reserves, in order to help limit extreme food price volatility", whose official indicator 2.c.1 is an "Indicator of food price anomalies" [1]. The alignment is literal rather than decorative: this study builds the timely market information the target names, and its outcome variable is the price whose volatility the indicator measures. Nationally it sits in the **Agro-Industrialisation Programme**, the first of the eighteen programmes of Uganda's Fourth National Development Plan, under **Objective 4, "Increase market access and competitiveness of agricultural products in domestic, regional and international markets"** [2, p. 83] - an objective whose own listed interventions include updating and rolling out the Uganda Market Information System [2, p. 83]. A forecast is of no use to a farmer who cannot act on it, which is why the prototype in Section V delivers advice rather than a number.

Three hypotheses were stated before modelling. **H1:** relative staple price does not differ across Uganda's four regions, controlling for commodity. **H2:** month-of-year has no effect on staple price. **H3:** retail and wholesale prices have the same central tendency within a commodity.

The dependent variable is `price`, a commodity's monthly price in a market in Ugandan shillings: continuous and strictly positive. Predictors are commodity identity, market geography, calendar position, price type and lags of the same series. The unit of analysis is one commodity, in one market, at one price type, in one month, giving 360 monthly series, none of which is treated as independent rows. The study follows CRISP-DM [16], and the evidence for each rejected alternative is in the notebooks.

## II. Data and Methods

### A. Data, privacy and preparation

The panel is World Food Programme Vulnerability Analysis and Mapping monthly food prices for Uganda, from the Humanitarian Data Exchange under a CC BY-IGO licence [3]. Collection is scripted: the resource URL is resolved through the CKAN API rather than hard-coded, the script aborts if an HTML error page arrives instead of a CSV, and a SHA-256 digest, licence and timestamp are recorded. The download gives 35,210 observations across 16 variables against required minima of 4,000 and 8, asserted in code so a shrunken re-download fails loudly. ReliefWeb was abandoned after both its API versions proved unavailable, leaving 834 documents from World Bank Documents and Reports and Europe PMC against a floor of 300.

**The corpus is less on-topic than the query implied, and this is reported rather than assumed.** Europe PMC matches on the whole record - subject headings, affiliations, references - while only the abstract is stored, so a document can satisfy a Uganda query without the stored text naming Uganda. Auditing the stored text, only 415 documents (49.8%) name Uganda at all: 94% of the World Bank subset against 31% of Europe PMC. Documents naming Uganda **or** topically about food and agriculture are kept, regional comparators being useful for themes; 34 were neither and were dropped, leaving 800. The corpus is therefore described as documents on food prices and food security, about half of them explicitly Ugandan.

Privacy is handled by **minimisation at collection time**: only identifier, source, date, title and text are kept, and author names are never requested. Residual e-mail addresses, telephone numbers and URLs are tokenised by patterns narrowed through measurement rather than copied: a conventional HTML-tag pattern destroyed 87 passages of real text, and a loose digit-run pattern flagged 205 year ranges as telephone numbers. Both counts are now zero.

Cleaning runs as nine ordered stages, and the order is itself a decision: scope precedes the outlier check, because with validity first the extreme-price list was contaminated by the non-food items the dataset also carries, reporting 287 outliers where food-only gives 156. Outliers are **flagged, not deleted**, so sensitivity analysis can refit without them. Lagged prices are built by **reindexing on (series, month - k)**, not `groupby().shift(1)`: a shift returns the previous *observed* row, so across a gap it supplies a stale price while appearing to supply last month's - 750 of 24,256 rows (3.1%). Twenty-three features were engineered in five groups.

### B. Models

A **Gamma GLM with a log link** [4] was chosen on four properties of the outcome: price is strictly positive, where least squares can predict a negative price; variance grows with the mean (variance-to-mean ratio 4,514), the Gamma variance function's own assumption; coefficients are multiplicative, so `exp(b) - 1` is a percentage price effect, the only form comparable across commodities on different scales; and it is **not** least squares on log price, which models the mean of the log and so returns a median. Two specifications are fitted, and the distinction is load-bearing: the **explanatory** model excludes lags, so its region and season coefficients are total effects comparable with the hypothesis tests, while the **predictive** model includes lags, making those coefficients conditional on last month's price and small by construction. A **region x season interaction** is included because the seasonal swing differs by region.

Four machine learning models each test a different assumption rather than padding a count: ridge regression (linear, regularised), a decision tree (piecewise constant), a random forest (bagging [6]) and histogram gradient boosting (boosting [7]), all as scikit-learn pipelines [8] so preprocessing refits inside every fold. Feature selection used one **filter** method (mutual information) and one **embedded** method (`SelectFromModel`). Text was lower-cased, tokenised, stop-word filtered with **negations retained** - the standard list removes *not* and *cannot*, collapsing 'not food insecure' into its opposite - lemmatised with WordNet rather than stemmed, so theme labels stay readable by a non-technical stakeholder, and vectorised with TF-IDF [10].

### C. Validation design and leakage control

Three leakage risks [15] were closed in code. **Target leakage**: `usdprice`, a deterministic transform of the target, is dropped at source, and an audit raises if it or anything correlated above threshold reappears. **Preprocessing leakage** is prevented by construction, all scaling sitting inside the pipeline. **Split leakage** was measured, not asserted: a random split reports 358 UGX mean absolute error against 616 UGX for a time-based split on the same data and model - 42% flattery, because adjacent months of one series land on both sides.

The hold-out is the most recent 12 months (2,260 observations), untouched until the final comparison. Tuning uses an **expanding window over calendar months**. Scikit-learn's `TimeSeriesSplit` is actively wrong here: it splits on row order, and the frame is sorted by (series, month) so lags can be built, so its folds mix eras while looking correct. The custom splitter partitions on the calendar and refuses groups that are not months, a guard added after the series identifier was passed to it by mistake and produced fold boundaries that looked plausible. GroupKFold by series answers a different question and is a secondary check at 330.6 UGX.

## III. Results

### A. Exploration and hypothesis tests

Price is strongly right-skewed (skewness 4.28, excess kurtosis 24.6), mean 3,288 UGX against median 2,000 UGX. Logging reduces skewness to 0.56 and raises the Shapiro-Wilk statistic from 0.551 to 0.975 - closer to normal without being normal. Normality is rejected on both scales at n = 26,537, so the statistic and the Q-Q plot carry the argument, not the p-value. Every price is strictly positive - the count of non-positive prices is 0 - which is the condition that makes the Gamma family admissible at all (Fig. 1).

Because commodities are not on a common scale, pooled tests use **relative price**, each price divided by its commodity's national median. All three nulls are rejected. For **H1**, Levene rejects equal variance (p < 0.0001), so Welch's ANOVA [12] is reported beside the classic one (F = 152.9, p < 0.0001) and Kruskal-Wallis agrees p < 0.0001); the result survives aggregation to 360 independent series means (p = 0.0044), so it is no artefact of counting dependent rows. **H2** is tested by Friedman, each of 356 series acting as its own block (p < 0.0001), because averaging a series over months would average the seasonal signal away. **H3** gives a median retail markup of +19.1% over 860 matched market-commodity-months (Wilcoxon p < 0.0001), but on only 4 commodities, wholesale being 5.5% of rows.

**The effect sizes are the substantive result.** Region explains 1.6% and season 0.3% of relative-price variation. Significant and important are not the same thing at this sample size, so both are treated as context for a forecast rather than as a forecast. The region-by-season lines also cross in notebook 01, which motivates the interaction term.

### B. Where the choice of test family matters

A scan of 5,407 two-group comparisons found the parametric and non-parametric families **never disagreed** across the 27 large-sample comparisons, but disagreed in 6.4% of the 5,380 market-pair ones. In the leading case, *Plantains: Lira vs Owino (price levels)*, a Welch t-test [12] gives p = 0.3112 against 9.39e-08 from a Mann-Whitney U [13]: the means (1,048, 1,117) are close while the medians (1,000, 800) are far apart, so a long right tail lifts one mean and inflates the variance the t-test divides by. The rank test is preferred, though **not** for clean assumptions - both assume an independence these serially correlated series lack.

### C. Inference, diagnostics and uncertainty

The interaction is supported on three criteria that do not share a weakness: a likelihood-ratio test on 9 added terms (p < 0.0001), a cluster-robust Wald test (p < 0.0001), necessary because the likelihood-ratio test ignores the clustering, and AIC (323,393 to 323,310).

**Dependence is the dominant inferential issue.** Across 353 series, 33.4% show lag-1 residual autocorrelation above 0.2 and the mean within-series Durbin-Watson statistic is 1.763 against 2.0 for independence. Cluster-robust standard errors by series [5] are 3.28 times the naive ones, so the naive errors would have published intervals roughly a third as wide as they should be. Dispersion is phi = 0.0316; unlike Poisson, the Gamma family estimates it freely, so deviance per degree of freedom close to phi (0.0279) is **expected** rather than evidence of mis-specification (Fig. 2).

**Uncertainty and sensitivity are distinct exercises.** Simulated prediction intervals, propagating parameter and observation uncertainty, cover 88.5% at a nominal 90%. The persistence elasticity was bootstrapped by resampling **whole series**, not rows [14], since resampling rows assumes the independence already ruled out: 0.5255 (SE 0.0352). Separately, eight **sensitivity** variants changed assumptions - sample scope, outlier handling, family, functional form - with inputs fixed; sample scope matters most, and is taken up in Section IV-C.

### D. Model comparison on a single shared hold-out

All models were scored on the identical 2,260 hold-out observations, and the evaluation script **asserts** that index before reporting anything: 'the same test set' is otherwise a promise, not a proof.

**Table I. Final comparison on the shared hold-out (2,260 observations, 2025-11 to 2026-10).**

| Model | MAE (UGX) | RMSE | MAPE (%) | Median AE | vs best baseline |
|---|---:|---:|---:|---:|---:|
| Baseline: persistence (last month's price) | 633 | 2,043 | 13.81 | 162 | +0.0% |
| Baseline: commodity mean | 907 | 2,130 | 21.45 | 394 | -43.3% |
| Statistical: Gamma GLM (log link) | 587 | 1,770 | 13.30 | 178 | +7.2% |
| Machine learning: best model | 586 | 1,696 | 13.89 | 194 | +7.4% |
| RECOMMENDED model | 587 | 1,770 | 13.30 | 178 | +7.2% |

Mean absolute error is the headline: linear in shillings, it reads as the error the officer would experience. Root mean squared error sits beside it, penalising the large misses that matter for spike warnings. R-squared was rejected as a headline, rewarding variance explained by the commodity mix rather than forecasting skill, and **F1, ROC-AUC, precision and recall are undefined here rather than merely unreported**, the outcome being continuous and positive.

Randomised search over six boosting parameters (100 fits) improved validation error from 626.8 to 393.8 UGX, the 244.5 UGX training-validation gap indicating variance rather than bias. **The tuned model did not win**: 595.1 UGX on the hold-out against 586 for untuned ridge, so the latter was carried forward - promoting the tuned family because it had received a budget would have rigged the comparison.

The **ablation study** removed features in their engineered groups, refitting each time. Removing the lag group degrades error by +328 UGX (+56.0%); every other group moves it by a few shillings, and removing geography *improves* error by 6.9 UGX, so that group carries noise. Column-wise ablation was rejected because dropping `price_lag1` alone lets `price_roll3` absorb its signal, reporting that the most important input does not matter. **Permutation importance** ranks `price_roll3`, `price_lag1`, `commodity_median_lag1` highest; impurity-based importances were rejected as biased towards high-cardinality features.

### E. Text analytics and integration

TF-IDF produced a 797 by 4,146 matrix, and K-means selected k = 8 - **but every silhouette score [11] is approximately 0.01, varying by about 0.002 across the whole grid**. Reported plainly: the corpus has no well-separated cluster structure, as expected of TF-IDF vectors of overlapping documents in high dimensions. K is justified by the interpretability of its top terms, and the themes are a navigational aid, not a claim of natural structure.

Adding commodity-level theme features improved mean absolute error by 3 UGX **at the project's single random seed**. Refitting both configurations at each of 8 seeds and differencing within each seed - a paired design, because most run-to-run variation is the booster's own seed sensitivity and moves both configurations together - reduces that to -0.1 UGX (SD 6.1), only 4 of 8 seeds favouring the features (sign test p = 1.00). **The sign flips with the seed, so no effect is demonstrated** and the single-seed figure was luck. The cause is structural too: the features are constant within commodity, which the model's commodity term already absorbs. The corpus earns its place indirectly - the prototype surfaces the dominant theme for the chosen commodity, so the officer sees that cassava discussion is dominated by mosaic and brown-streak disease. The join key is commodity, on measured coverage (35% of the corpus against 7% for district names).

## IV. Discussion

### A. Recommendation

**The Gamma GLM is recommended.** The machine learning representative is better by 1.3 UGX of mean absolute error, 0.05% of a typical price, while an officer advising on when to sell acts on movements of hundreds of shillings. Against that negligible gain the GLM offers coefficients that read as percentage price effects with confidence intervals; intervals calibrated to 88.5% at nominal 90%; smooth extrapolation through the log link, where tree ensembles cannot predict outside the trained range and would under-predict during inflation; and a refit in seconds. **An officer who must justify advice in a meeting can quote a coefficient; nobody can quote an ensemble.**

### B. Four techniques that are not interchangeable

**Table II. Distinctions maintained throughout this study.**

| Technique | What changes | Question answered | Reported in |
|---|---|---|---|
| Sensitivity analysis | the **assumptions** | does the conclusion survive? | III-C |
| Ablation study | **features are removed** | which inputs drive predictions? | III-D |
| Feature importance | nothing; the model is interrogated | what contributed, and how much? | III-D |
| Explainability | nothing; a prediction is decomposed | how was this forecast formed? | III-D, prototype |

Sensitivity analysis and ablation answer opposite questions, so a study reporting one under the other's name has done neither.

### C. Limitations and ethics

**Coverage.** Only 43 markets are monitored and about 39% of the modelled panel comes from refugee settlement markets, so it does not describe remote rural ones. Settlement prices also move about 1.5 times as sharply month-to-month, so one headline accuracy figure overstates reliability precisely where the stakes are highest. **Unobserved drivers.** The model cannot see rainfall, transport and fuel costs, harvest calendars, border closures or market arrivals, so a shock in any of them will not be anticipated, and the season variable is a four-level proxy flagged for verification. **Thin margin.** It improves on quoting last month's price by about 7.2%, so decisions worth less than that should not be automated on its output.

**Ethics.** A forecast released only to traders weakens smallholders' bargaining position and widens the information asymmetry this project exists to narrow, so any deployment must reach farmer groups and the district office simultaneously, in plain language. Because much of the panel covers refugee settlement markets, re-identification was treated as a safeguarding matter rather than a compliance formality and handled by collecting no personal data at all.

## V. Deployment, Monitoring and Retraining

A Streamlit prototype loads the saved artefact and turns a forecast into advice - hold, sell, or no strong signal - with the drivers behind it, the relevant literature theme, and a volatility warning for refugee settlement markets. It separates a one-step-ahead forecast from a seasonal what-if, the model being able to forecast only the month after the last observation, and it quotes its measured hold-out error rather than an adjective. Nothing is trained in the application. One detail proved essential: the model class lives in its own module, because a class defined in a directly-run script pickles as `__main__.ClassName` and loads nowhere else, so portability is verified in a separate process.

**Table III. Monitoring plan.**

| Signal | Threshold | Action |
|---|---|---|
| Rolling 3-month MAE against persistence | above 633 UGX for 2 consecutive months | withdraw the model, do not patch it |
| Prediction-interval coverage | drifts from nominal 90% | recalibrate intervals |
| Population Stability Index, any top-5 feature | above 0.2 | investigate drift; consider retraining |
| Unseen-category fallback rate | rising trend | market or commodity mix has changed |
| Data freshness | no new published month within 45 days | alert; do not forecast on stale inputs |
| Scheduled refresh | quarterly regardless | champion-challenger on the same held-out months |

Reproducibility is a property of the repository, not of this report: seed 42, dependencies pinned in `requirements.txt`, and eleven commands in README.md that rebuild every number here from the raw download.

The first entry matters most: a stated condition for switching the tool off, because a model quietly wrong for six months does more harm than no model. The ablation also yields a procurement recommendation - the forecast runs almost entirely on price persistence, so money should go to collecting rainfall, transport costs, harvest calendars and market arrivals rather than to further market metadata or further modelling.

## VI. Conclusion

All three hypotheses were rejected, with effect sizes small enough that region and season are context rather than forecast. A Gamma GLM and four machine learning models were compared on one shared hold-out, verified identical by assertion; both families beat the persistence baseline by about 7.4% and differed from each other by 1.3 UGX. The **Gamma GLM is recommended** on interpretability, calibrated uncertainty, safe extrapolation and maintenance cost, and the text features' negative result is retained rather than quietly dropped. The most useful finding for the stakeholder is the least glamorous: last month's price is already a strong forecast, so any system must be judged against it and withdrawn when it stops winning.

## Figures to insert

**Insert the first two, and keep the numbering.** At 12 pt with 1.5 spacing each figure costs roughly 160 words of argument, and the exam sets no figure count, so the two that carry an argument the prose cannot make earn their space. The rest stay in the notebooks, where they cost nothing. The prose cites Fig. 1 and Fig. 2 and nothing else, so promoting an optional figure means numbering it Fig. 3, citing it in the text, and cutting about 160 words to pay for the space. If the formatted page count comes out under 12, the model-comparison figure is the one to promote first.

- `reports/figures/eda_univariate.png` (available) - **Fig. 1** - Price distribution on raw and log scales, normal Q-Q plot of log price, and median relative price over time. Carries the whole case for the Gamma family.
- `reports/figures/stat_diagnostics.png` (available) - **Fig. 2** - Gamma GLM diagnostics: residuals, calibration by decile and influence.
- `reports/figures/ml_summary.png` (available) - *Optional, first to promote* - Model comparison, ablation by feature group and permutation importance. One figure for three results, all of which Table I and Section III-D already state in numbers.
- `reports/figures/eda_multivariate.png` (available) - *Optional* - Median relative price by region and season; non-parallel lines motivate the interaction.
- `reports/figures/eda_bivariate.png` (available) - *Optional* - Relative price by region, season and price type.
- `reports/figures/stat_prediction_intervals.png` (available) - *Optional* - Simulated 90% prediction intervals against observed hold-out prices.
- `reports/figures/nlp_themes.png` (available) - *Optional* - Corpus themes: silhouette and inertia across k, with top terms per theme.

## References

[1] United Nations Department of Economic and Social Affairs, "Goal 2: End hunger, achieve food security and improved nutrition and promote sustainable agriculture - targets and indicators," Sustainable Development Goals knowledge platform. [Online]. Available: https://sdgs.un.org/goals/goal2 (accessed 7 December 2026). Target 2.c and indicator 2.c.1 are quoted from this page verbatim.

[2] Republic of Uganda, National Planning Authority, "Fourth National Development Plan (NDPIV) 2025/26-2029/30," Kampala, Uganda, March 2025, p. 83. [Online]. Available: https://npa.go.ug/wp-content/uploads/2025/12/Fourth-National-Development-Plan-NDPIV.pdf (accessed 7 December 2026). The page number is the one printed in the document.

[3] World Food Programme, "Uganda - Food Prices," Vulnerability Analysis and Mapping, published via the Humanitarian Data Exchange, CC BY-IGO licence. [Online]. Available: https://data.humdata.org/dataset/wfp-food-prices-for-uganda

[4] P. McCullagh and J. A. Nelder, Generalized Linear Models, 2nd ed. London, U.K.: Chapman and Hall, 1989.

[5] A. C. Cameron and D. L. Miller, "A practitioner's guide to cluster-robust inference," Journal of Human Resources, vol. 50, no. 2, pp. 317-372, 2015.

[6] L. Breiman, "Random forests," Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.

[7] J. H. Friedman, "Greedy function approximation: a gradient boosting machine," Annals of Statistics, vol. 29, no. 5, pp. 1189-1232, 2001.

[8] F. Pedregosa et al., "Scikit-learn: machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.

[9] S. Seabold and J. Perktold, "Statsmodels: econometric and statistical modeling with Python," in Proc. 9th Python in Science Conf., 2010, pp. 92-96.

[10] K. Sparck Jones, "A statistical interpretation of term specificity and its application in retrieval," Journal of Documentation, vol. 28, no. 1, pp. 11-21, 1972.

[11] P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," Journal of Computational and Applied Mathematics, vol. 20, pp. 53-65, 1987.

[12] B. L. Welch, "The generalization of Student's problem when several different population variances are involved," Biometrika, vol. 34, no. 1-2, pp. 28-35, 1947.

[13] H. B. Mann and D. R. Whitney, "On a test of whether one of two random variables is stochastically larger than the other," Annals of Mathematical Statistics, vol. 18, no. 1, pp. 50-60, 1947.

[14] H. R. Kunsch, "The jackknife and the bootstrap for general stationary observations," Annals of Statistics, vol. 17, no. 3, pp. 1217-1241, 1989.

[15] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: formulation, detection, and avoidance," ACM Trans. Knowledge Discovery from Data, vol. 6, no. 4, pp. 1-21, 2012.

[16] P. Chapman et al., "CRISP-DM 1.0: step-by-step data mining guide," SPSS Inc., 2000.

---

## Page budget (delete before submission)

**The last measurement is stale.** `src/make_pdf.py` last measured 11 pages for a different version of this prose. Re-run `python src/make_pdf.py`, then this script, to refresh it.

At 12 pt Trebuchet MS, 1.5 spacing, A4 with 1 inch margins, a full page holds about 392 words or 32 lines. This document, excluding this section and the figure list, contains **3,412 words of prose** (8.7 pages), **408 words of references** (1.0), and **59 fixed lines** of headings, table rows and code (1.8). With 2 figures at roughly 0.4 of a page each (0.8), the formatted report comes to approximately **12.4 pages** - **OVER the 12-page limit by about 0.4 pages - cut about 147 words, or drop a figure and cut -9**.

Word budget: **3,673 words** of prose and references for a 12-page report, **2,105** for an 8-page one; the document has 3,820. Each figure removed buys back about 157 words. If a cut is needed, take it from Section III, which carries the most detail that is also recorded in the notebooks.

**This estimate sits close to the limit, which is why the real count is measured rather than trusted to arithmetic.** If the measured count comes out over, `make_pdf.py` already tries the levers in order - figures at 70%, then at 60% of the column width with the reference list single-spaced - and reports which one it used. If it comes out under 12 with room to spare: promote `ml_summary.png` to Fig. 3, cite it in Section III-D, and restore the sensitivity-versus-ablation sentence in Section IV-B.
