"""Load the fitted pipeline and forecast the next 90 days."""

from datetime import date
from numbers import Integral
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import HORIZON, INPUTS, ROOT
from src.feature_engineering import FeatureEngineer

MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
SCHEMA_VERSION = 1


def load_model(path: Path = MODEL_PATH) -> tuple[Pipeline, str]:
    """Load an artifact produced by this project from a trusted local source."""
    try:
        bundle = joblib.load(path)
        pipeline = bundle["pipeline"]
        run_id = bundle["run_id"]
        if (
            bundle["schema_version"] != SCHEMA_VERSION
            or not isinstance(pipeline, Pipeline)
            or not isinstance(pipeline.named_steps.get("features"), FeatureEngineer)
            or not isinstance(run_id, str)
        ):
            raise ValueError("Incompatible model format.")
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot load {path.name}. Train a new model with python -m src.train.") from exc
    return pipeline, run_id


def forecast_dates(origin: date, days: int = HORIZON) -> pd.DatetimeIndex:
    """Generate daily target dates beginning the day after the forecast origin."""
    if isinstance(days, bool) or not isinstance(days, Integral) or not 1 <= days <= HORIZON:
        raise ValueError(f"Forecast length must be an integer from 1 to {HORIZON} days.")
    start = pd.Timestamp(origin)
    if pd.isna(start) or start.tz is not None or start != start.normalize():
        raise ValueError("Forecast origin must be a timezone-free calendar date.")
    return pd.date_range(start + pd.Timedelta(days=1), periods=int(days), freq="D", name="date")


def nonnegative(predictions) -> np.ndarray:
    """Apply the same lower bound during evaluation and serving."""
    results = np.asarray(predictions, dtype=float)
    if results.ndim != 1 or not np.isfinite(results).all():
        raise ValueError("Model predictions must be a one-dimensional array of finite values.")
    return np.maximum(results, 0)


def predict_demand(pipeline: Pipeline, store: int, item: int, days: int = HORIZON) -> pd.DataFrame:
    """Forecast daily units for a known store-item pair from the fitted origin."""
    for name, value in (("store", store), ("item", item)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    snapshot = pipeline.named_steps["features"]
    dates = forecast_dates(snapshot.origin_, days)
    requests = pd.DataFrame({"date": dates, "store": store, "item": item})
    return requests.assign(forecast=nonnegative(pipeline.predict(requests[INPUTS])))
