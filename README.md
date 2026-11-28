# Retail Demand Forecasting

Forecast daily unit sales for 50 products across 10 stores over a 90-day horizon. The Streamlit dashboard shows sales history, forecasts, model accuracy and SHAP explanations, with CSV export for planning.

## Data and methodology

The dataset contains 913,000 daily observations for 500 store-item pairs from January 2013 through December 2017. Each row records the date, store, item and units sold. [Dataset provenance and usage terms](data/README.md)

1. **Build point-in-time features.** Calendar features, prior-year same-weekday sales, recent demand and store-item averages use information available at the forecast origin.
2. **Select the model chronologically.** Three expanding 90-day folds guide tuning for LightGBM, XGBoost and HistGradientBoosting. A separate validation period selects the model by SMAPE.
3. **Evaluate and serve.** Compare the selected model with a seasonal average on the final 90 days. Refit through the last observed date, then serve the next 90 days with the saved model.

Training writes a fitted Joblib pipeline and evaluation reports. Streamlit loads both directly, and local MLflow tracks experiments and model artifacts. [Training entry point](src/train.py)

## Verified results

LightGBM was selected on validation. The holdout covers **45,000 store-item days** from 3 October through 31 December 2017. The baseline averages five same-weekday observations around the prior-year date.

| Model | MAE | RMSE | SMAPE | WAPE | R² | Bias |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM** | **5.86** | **7.60** | **12.37%** | **10.72%** | **0.9287** | **−0.40%** |
| Seasonal historical average | 7.07 | 9.33 | 14.64% | 12.95% | 0.8924 | −4.09% |

LightGBM reduced holdout SMAPE by **2.27 percentage points** (15.5% relative). The evaluation covers one season and uses recorded sales as a proxy for demand. [Model comparison](reports/model_comparison.csv) · [Run manifest](reports/run.json) · [Report inventory](reports/README.md)

## Run locally

Install uv, then run the following from the repository root. [uv documentation](https://docs.astral.sh/uv/)

```sh
uv python install 3.11
uv sync --locked
uv run --locked python -m src.train
uv run --locked python -m scripts.check_model_quality
uv run --locked streamlit run app.py
```

Open `http://localhost:8501`. The bundled forecast starts on 1 January 2018. Training generates the model and dashboard reports.

![Streamlit dashboard showing historical sales and a 90-day forecast](docs/dashboard.png)

Run tests with `uv run --locked pytest` and view experiments with `uv run --locked mlflow ui --backend-store-uri ./mlruns`. [Analysis notebook](notebooks/demand_analysis.ipynb)

## Docker

Run training and the model quality check before building the image, so it includes the fitted pipeline and reports.

```sh
docker build -t retail-demand-forecasting .
docker run --rm -p 8501:8501 retail-demand-forecasting
```

