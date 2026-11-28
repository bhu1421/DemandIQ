"""Forecast metrics, report precision and seasonal benchmark checks."""

from io import StringIO

import numpy as np
import pandas as pd
import pytest

from scripts.check_model_quality import benchmark_failures
from src.evaluate import grouped_errors, holdout_predictions, metrics, smape


def test_metrics_against_known_errors():
    results = metrics([0, 10, 30], [0, 20, 20])
    assert results == pytest.approx(
        {
            "mae": 20 / 3,
            "rmse": np.sqrt(200 / 3),
            "smape": (2 / 3 + 2 / 5) * 100 / 3,
            "wape": 50,
            "r2": 4 / 7,
            "bias_pct": 0,
        }
    )
    assert smape([0, 0], [0, 0]) == 0
    assert smape([10], [0]) == 200
    assert np.isnan(metrics([0], [0])["wape"])
    assert metrics([20], [15])["bias_pct"] == -25
    with pytest.raises(ValueError, match="same length"):
        metrics([1, 2], [1])


def test_grouped_errors_use_rows_within_each_entity():
    frame = pd.DataFrame(
        {
            "store": [1, 2, 2],
            "actual": [20, 25, 25],
            "forecast": [10, 20, 20],
            "baseline": [20, 15, 15],
        }
    )
    summary = grouped_errors(frame, "store").set_index("store")
    assert summary.loc[1, "bias_pct"] == -50
    assert summary.loc[2, "wape"] == 20
    assert summary.loc[2, "baseline_wape"] == 40


def test_baseline_metrics_survive_prediction_csv_roundtrip(panel):
    holdout = panel.head(90)
    baseline = np.asarray(holdout.sales, dtype=np.float32) / np.float32(1.13)
    predictions = holdout_predictions(holdout, baseline, baseline)
    restored = pd.read_csv(StringIO(predictions.to_csv(index=False)), float_precision="round_trip")
    actual = metrics(holdout.sales, baseline)
    assert metrics(restored.actual, restored.baseline) == actual


def test_quality_limits_use_measured_baseline_and_signed_bias():
    baseline = {"smape": 14, "wape": 12, "bias_pct": -6}
    assert benchmark_failures({"smape": 12, "wape": 11, "bias_pct": 5}, baseline, "test") == []
    errors = benchmark_failures({"smape": 15, "wape": 11, "bias_pct": -7}, baseline, "test")
    assert len(errors) == 2
    assert "smape" in errors[0] and "bias_pct" in errors[1]
