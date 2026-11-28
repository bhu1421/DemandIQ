"""Forecast metrics and reproducible holdout diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.data import INPUTS, SEED, TARGET

BASELINE = "Seasonal historical average"


def _percent_ratio(numerator: float, denominator: float) -> float:
    return 100 * numerator / denominator if denominator else np.nan


def smape(actual, forecast) -> float:
    """Average absolute symmetric percentage error; a zero-zero pair scores zero."""
    observed, predicted = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    denominator = np.abs(observed) + np.abs(predicted)
    terms = np.divide(
        2 * np.abs(predicted - observed), denominator, out=np.zeros_like(denominator), where=denominator != 0
    )
    return float(100 * terms.mean())


def metrics(actual, forecast) -> dict[str, float]:
    """Evaluate point forecasts at the store-item-day grain."""
    observed, predicted = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape or not observed.size:
        raise ValueError("Actuals and forecasts must be nonempty vectors of the same length.")
    if not (np.isfinite(observed).all() and np.isfinite(predicted).all()):
        raise ValueError("Actuals and forecasts must be finite.")
    errors = predicted - observed
    return {
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "smape": smape(observed, predicted),
        "wape": _percent_ratio(float(np.abs(errors).sum()), float(np.abs(observed).sum())),
        "r2": float(r2_score(observed, predicted)) if len(observed) > 1 else np.nan,
        "bias_pct": _percent_ratio(float(errors.sum()), float(np.abs(observed).sum())),
    }


def holdout_predictions(holdout: pd.DataFrame, model, baseline) -> pd.DataFrame:
    """Keep actuals, both forecasts and forecast leads for error analysis."""
    return holdout[INPUTS].assign(
        actual=holdout[TARGET],
        forecast=np.asarray(model, dtype=float),
        baseline=np.asarray(baseline, dtype=float),
        lead_day=(holdout.date - holdout.date.min()).dt.days + 1,
    )


def grouped_errors(predictions: pd.DataFrame, group: str) -> pd.DataFrame:
    """Compare the selected model and baseline within a store, item or lead group."""
    rows = []
    for entity, segment in predictions.groupby(group, observed=True):
        rows.append(
            {
                group: entity,
                "rows": len(segment),
                "actual_units": int(segment.actual.sum()),
                **metrics(segment.actual, segment.forecast),
                **{f"baseline_{k}": v for k, v in metrics(segment.actual, segment.baseline).items()},
            }
        )
    return pd.DataFrame(rows)


def write_diagnostics(predictions: pd.DataFrame, destination: Path) -> None:
    """Save row-level forecasts, breakdowns and test diagnostic figures."""
    import matplotlib.pyplot as plt

    predictions.to_csv(
        destination / "test_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    for group in ["store", "item", "lead_day"]:
        grouped_errors(predictions, group).to_csv(destination / f"errors_by_{group}.csv", index=False)

    figures = destination / "figures"
    figures.mkdir(exist_ok=True)
    daily = predictions.groupby("date")[["actual", "forecast", "baseline"]].sum()
    ax = daily.rename(columns=str.title).plot(figsize=(11, 4), color=["#183b56", "#087f8c", "#cd7540"])
    ax.set(title="Held-out 90 days", ylabel="Total units per day", xlabel="")
    ax.figure.savefig(figures / "actual_vs_forecast.png", bbox_inches="tight", dpi=140)
    plt.close(ax.figure)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    sample = predictions.sample(min(4500, len(predictions)), random_state=SEED)
    axes[0].scatter(sample.actual, sample.forecast, s=7, alpha=0.25, color="#087f8c")
    limit = max(sample.actual.max(), sample.forecast.max())
    axes[0].plot([0, limit], [0, limit], color="#183b56", linestyle="--")
    axes[0].set(xlabel="Actual units", ylabel="Forecast units", title="Store-item-day forecasts")
    axes[1].hist(predictions.actual - predictions.forecast, bins=50, color="#087f8c")
    axes[1].axvline(0, color="#183b56", linestyle="--")
    axes[1].set(xlabel="Actual minus forecast (units)", ylabel="Rows", title="Residual distribution")
    fig.savefig(figures / "residuals.png", bbox_inches="tight", dpi=140)
    plt.close(fig)


def write_explainability(regressor, features: pd.DataFrame, target: pd.Series, destination: Path) -> None:
    """Explain the frozen test model with TreeSHAP and permutation importance."""
    import matplotlib.pyplot as plt
    import shap
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import make_scorer

    from src.predict import nonnegative

    def clipped_smape(actual, forecast):
        return smape(actual, nonnegative(forecast))

    sample = features.sample(min(1200, len(features)), random_state=SEED)
    importance = permutation_importance(
        regressor,
        sample,
        target.loc[sample.index],
        scoring=make_scorer(clipped_smape, greater_is_better=False),
        n_repeats=3,
        random_state=SEED,
    )
    explained = shap.TreeExplainer(regressor)(sample.iloc[:600])
    summary = pd.DataFrame(
        {
            "feature": sample.columns,
            "mean_abs_shap": np.abs(explained.values).mean(axis=0),
            "permutation_smape_increase": importance.importances_mean,
            "permutation_std": importance.importances_std,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    summary.to_csv(destination / "feature_importance.csv", index=False)

    figures = destination / "figures"
    shap.plots.beeswarm(explained, max_display=12, show=False)
    plt.savefig(figures / "shap_summary.png", bbox_inches="tight", dpi=140)
    plt.close()
    shap.plots.waterfall(explained[0], max_display=11, show=False)
    plt.savefig(figures / "shap_waterfall.png", bbox_inches="tight", dpi=140)
    plt.close()

    top = summary.nlargest(12, "permutation_smape_increase").sort_values("permutation_smape_increase")
    ax = top.plot.barh(x="feature", y="permutation_smape_increase", legend=False, color="#087f8c")
    ax.set(xlabel="SMAPE increase (percentage points)", ylabel="", title="Permutation feature importance")
    ax.figure.savefig(figures / "permutation_importance.png", bbox_inches="tight", dpi=140)
    plt.close(ax.figure)
