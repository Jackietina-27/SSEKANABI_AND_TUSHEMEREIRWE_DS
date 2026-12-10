# Slide deck outline - DSC8203 presentation

**Constraints from the exam paper.** At most 15 slides. 15 minutes. **Both members must present.** The 15 presentation marks are awarded **individually**, so each member must own and be able to defend their slides without help.

Suggested timing: 10 minutes of presentation, 5 of questions. Allow about 45 seconds per content slide.

| # | Slide | Presenter | Key content | Time |
|---|---|---|---|---|
| 1 | Title and the decision | A12345 | Project title, both access numbers. One sentence: a district officer must advise 'sell now or hold' and has no forward-looking information. | 0:30 |
| 2 | Problem, stakeholder, SDG and NDP | A12345 | District Agricultural Officer. SDG 2 target 2.c: timely access to market information, to limit extreme food price volatility; indicator 2.c.1 is food price anomalies. NDP IV Programme 1, Objective 4, p. 83: market access and competitiveness. | 0:45 |
| 3 | Hypotheses and variables | A12345 | H1 region, H2 season, H3 retail vs wholesale, each with null and alternative. Dependent variable price; unit of analysis is commodity x market x pricetype x month (360 series). | 0:45 |
| 4 | Data, licensing and privacy | A12346 | WFP via HDX, CC BY-IGO; 26,537 cleaned observations. 797 text documents. Minimisation at collection; ReliefWeb abandoned on evidence (HTTP 410 / 403). | 0:45 |
| 5 | Cleaning and the lag bug | A12346 | Nine ordered stages; scope before validity (287 outliers -> 156). Calendar lags, not groupby().shift(1): 750 rows would have carried a stale price labelled 'last month'. | 0:45 |
| 6 | EDA in one picture | A12346 | Skewness 4.3; mean 3,288 vs median 2,000 UGX. Region x season lines are not parallel -> interaction. | 0:45 |
| 7 | Hypothesis tests and effect sizes | A12345 | All three nulls rejected, and they survive aggregation to 360 series means. But region explains 1.6% and season 0.3%. Significant is not important. | 0:45 |
| 8 | When the test family matters | A12345 | 5,407 comparisons: zero disagreements at large n, about 6% among market pairs. Lead case: means nearly equal, medians far apart. | 0:45 |
| 9 | Statistical model and interpretation | A12346 | Gamma GLM, log link: positive outcome, variance grows with mean, coefficients are percentage effects, and it is not OLS on log price. Explanatory vs predictive specification. | 0:45 |
| 10 | Leakage and validation | A12345 | usdprice dropped at source. Random split 358 vs time split 616 UGX - 42% flattery. MonthBlockSplit, not TimeSeriesSplit, because row order is not chronological. | 0:45 |
| 11 | Dependence and uncertainty | A12346 | 33% of series autocorrelated; cluster-robust SEs are 3.3x naive. Intervals cover 88.5% at nominal 90%. | 0:45 |
| 12 | ML comparison and ablation | A12345 | Four models including bagging and boosting. Tuning: 627 -> 394 UGX CV. Ablation: lags carry the model; everything else is worth a few shillings. | 0:45 |
| 13 | Table I and the recommendation | A12346 | One shared hold-out of 2,260 observations (2025-11 to 2026-10), identical index asserted. Both families beat persistence (633 UGX) by about 7%; they differ by 1.3 UGX. **Recommend the GLM** on interpretability, intervals, extrapolation, maintenance. | 0:50 |
| 14 | Text analytics and the honest negative | A12345 | TF-IDF, 8 themes, silhouette ~0.01 - K justified on readability, not separation. Text features gained 3 UGX at one seed but -0.1 UGX across 8 paired seeds (sign test p = 1.00) -> no effect demonstrated. | 0:45 |
| 15 | Prototype demo, monitoring, ethics | A12346 | Live app: input, forecast with interval, recommendation. Withdraw if rolling MAE exceeds persistence for 2 months. Forecasts must reach farmer groups and the office at the same time. | 1:00 |

**Split as written:** A12345 presents slides 1, 2, 3, 7, 8, 10, 12, 14 (eight slides); A12346 presents 4, 5, 6, 9, 11, 13, 15 (seven slides). Both therefore cover framing, methods, results and limitations, so neither is examined on only one part of the lifecycle.

## Defence questions to rehearse

Each member should be able to answer every question below, not only those about their own slides.

**Q1. Why a Gamma GLM rather than OLS on log price?**

OLS on log price models the mean of the log, which back-transforms to a median and needs a smearing correction. The GLM models the mean of price directly on a log link, and the report requires a mean. Gamma also assumes variance grows with the mean, which this data does.

**Q2. Your effect sizes are tiny. Is the finding real?**

The nulls are rejected and the rejections survive aggregation to independent series means, so the differences are real. They are also small - region explains about 1.6% of relative-price variation. Both statements are in the report; we treat region and season as context, not as a forecast.

**Q3. Why not recommend the model with the lowest error?**

The gap is about one shilling on a typical price near 2,400, which is below the movements the officer acts on. Against that, the GLM gives interpretable coefficients, calibrated intervals, safe extrapolation during inflation, and cheap maintenance.

**Q4. What is the difference between your sensitivity analysis and your ablation study?**

Sensitivity analysis changed the assumptions - sample scope, outlier handling, family, functional form - with the inputs fixed, and asked whether the conclusion survived. The ablation removed inputs with the assumptions fixed and asked what happened to accuracy. One is about truth, the other about prediction.

**Q5. Why is TimeSeriesSplit wrong for this data?**

It splits on row order. Our frame is sorted by series then month so that lags can be built, so row order is not chronological; those folds would mix eras and leak the future into the past while looking correct. We split on the calendar instead, and the splitter refuses groups that are not months.

**Q6. Your silhouette scores are 0.01. Why cluster at all?**

Because the themes are used as a navigational aid, not as a claim of natural structure. We state that the silhouette does not justify K and that the top terms do. Presenting 0.01 as evidence of structure would be misleading.

**Q7. Did the text analytics help?**

No, and we say so. One seed showed a gain of about 3 UGX, so we refitted both configurations at 8 seeds and differenced within each seed. The mean difference is -0.1 UGX, only 4 of 8 seeds favour the text features, and the sign test gives p = 1.00. The features are also constant within commodity, which the model's commodity term already absorbs. The corpus earns its place by giving the officer context in the app.

**Q8. How do you know there is no leakage?**

usdprice is a deterministic transform of the target and is named in config and dropped at source; an audit function raises if it or anything correlated above threshold reappears. Preprocessing is inside the pipeline so it refits per fold. And we measured the cost of the split choice: random 358 vs time-based 616 UGX.

**Q9. What would make you switch this model off?**

Rolling three-month MAE above the persistence baseline for two consecutive months. Also interval coverage drifting from 90%, PSI above 0.2 on a top-five feature, or no new published month in 45 days.

**Q10. Who did what?**

See CONTRIBUTIONS.md, which records ownership per milestone. Both members can defend every section; the split above is for presentation time, not for knowledge.

## Before you present

- [ ] Replace both access numbers on slide 1 and throughout
- [ ] Re-check the two policy citations on slide 2 still resolve: SDG 2.c (sdgs.un.org) and NDP IV Programme 1 Objective 4, p. 83
- [ ] Rehearse the app demo offline; have screenshots as a fallback in case the prototype will not start on the day
- [ ] Time a full run-through: 15 slides in 10 minutes is tight
- [ ] Each member must be able to answer questions on the other's slides, because the marks are individual