# Final model comparison

All models evaluated on the same 2,260 hold-out observations (2025-11 to 2026-10), which no model saw during training or tuning.

| Model | MAE (UGX) | RMSE | MAPE % | Median AE | vs best baseline |
|---|---:|---:|---:|---:|---:|
| Baseline: persistence (last month's price) | 633 | 2,043 | 13.81 | 162 | +0.0% |
| Baseline: commodity mean | 907 | 2,130 | 21.45 | 394 | -43.3% |
| Statistical: Gamma GLM (log link) | 587 | 1,770 | 13.30 | 178 | +7.2% |
| Machine learning: best model | 586 | 1,696 | 13.89 | 194 | +7.4% |
| RECOMMENDED model | 587 | 1,770 | 13.30 | 178 | +7.2% |

**Metric choice.** MAE is the headline because it is linear in shillings and reads directly as the typical error a district officer would experience. RMSE is reported alongside because it penalises large misses, which matter for spike warnings; the gap between the two measures how tail-driven the error is. MAPE allows comparison across commodities whose prices differ by orders of magnitude. F1, ROC-AUC, precision and recall are **not applicable**: the outcome is a continuous positive price, so those metrics are undefined here rather than merely unreported.

**Reading the baseline column.** Persistence - simply quoting last month's price - is a strong rule for food prices. Any model that does not clearly beat it is not earning its operational cost.