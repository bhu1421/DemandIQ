# Evaluation reports

The checked-in tables and run manifest record the full-panel reference run. Rebuild all reports with `uv run --locked python -m src.train`.

| Output | Contents |
|---|---|
| `run.json` | Run ID, split windows, input and artifact fingerprints, feature configuration, EDA and test metrics |
| `cv_scores.csv` | Per-fold SMAPE, configuration, origin and fit time for each candidate and the seasonal baseline |
| `model_comparison.csv` | Mean CV SMAPE for each winning configuration, validation metrics and final test metrics for LightGBM and the baseline in the reference run |
| `errors_by_store.csv`, `errors_by_item.csv`, `errors_by_lead_day.csv` | Store, product and lead-day errors, paired with benchmark metrics |
| `feature_importance.csv` | Mean absolute TreeSHAP contributions and permutation SMAPE increases |
| `test_predictions.csv.gz` | Regenerable 45,000-row holdout with actuals, both forecasts and forecast lead |
| `figures/` | Evaluation plots from training and exploratory charts from the analysis notebook |

Execute the notebook to generate demand trend, seasonality and product-level plots in `reports/figures/`. [Analysis notebook](../notebooks/demand_analysis.ipynb)

```sh
uv run --locked jupyter nbconvert --to notebook --execute notebooks/demand_analysis.ipynb --output demand_analysis_executed --output-dir reports
```

Forecast accuracy is calculated per store-item-day. The time-series plot sums units by day for visual inspection. Signed bias is positive when total forecast exceeds total actual sales.

The quality check verifies artifact fingerprints and recomputes test metrics. Release limits are the reference forecast's measured SMAPE, WAPE and absolute bias on the respective validation and test windows. Run it against the model and reports from the same training run.
