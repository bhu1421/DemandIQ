"""Verify run provenance and enforce benchmark-relative accuracy and bias limits."""

import argparse
import hashlib
import json
import logging
from math import isclose, isfinite
from pathlib import Path

import pandas as pd

from src.data import HORIZON, ROOT
from src.evaluate import BASELINE, metrics

LOG = logging.getLogger(__name__)


def benchmark_failures(model: dict, baseline: dict, split: str) -> list[str]:
    """Require accuracy and absolute bias at least as good as the seasonal reference."""
    problems = []
    for name in ("smape", "wape", "bias_pct"):
        score, threshold = abs(float(model[name])), abs(float(baseline[name]))
        if not isfinite(score) or not isfinite(threshold) or score > threshold + 1e-9:
            problems.append(f"{split} | {name}: {score:.4f} exceeds benchmark limit {threshold:.4f}")
    return problems


def check_quality(output: Path) -> list[str]:
    reports = output / "reports"
    run = json.loads((reports / "run.json").read_text(encoding="utf-8"))
    comparison_path = reports / "model_comparison.csv"
    prediction_path = reports / "test_predictions.csv.gz"
    artifact = output / "models" / "final_pipeline.joblib"
    for path, field in [
        (prediction_path, "test_predictions_sha256"),
        (artifact, "model_sha256"),
        (comparison_path, "comparison_sha256"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != run[field]:
            return [f"{path.name} differs from the artifact recorded for this run."]

    comparison = pd.read_csv(comparison_path).set_index("model")
    predictions = pd.read_csv(prediction_path, parse_dates=["date"], float_precision="round_trip")
    test = run["windows"]["test"]
    if (
        len(predictions) != test["rows"]
        or predictions.date.nunique() != HORIZON
        or str(predictions.date.min().date()) != test["start"]
        or str(predictions.date.max().date()) != test["end"]
        or predictions.duplicated(["date", "store", "item"]).any()
    ):
        return ["Test predictions do not match the recorded holdout window."]

    champion = run["model"]
    validation = comparison.loc[[champion, BASELINE]].filter(like="val_")
    validation.columns = validation.columns.str.removeprefix("val_")
    scores = {
        champion: metrics(predictions.actual, predictions.forecast),
        BASELINE: metrics(predictions.actual, predictions.baseline),
    }
    failures = benchmark_failures(validation.loc[champion], validation.loc[BASELINE], "validation")
    failures += benchmark_failures(scores[champion], scores[BASELINE], "test")
    for model, recorded in scores.items():
        for key, value in recorded.items():
            if not isclose(value, run["test_metrics"][model][key], rel_tol=1e-9, abs_tol=1e-9):
                failures.append(f"Recomputed {model} test {key} differs from the run manifest.")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        failures = check_quality(args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        failures = [f"{exc}. Regenerate model and reports with python -m src.train."]
    for failure in failures:
        LOG.error("%s", failure)
    if failures:
        return 1
    LOG.info("Model meets the seasonal benchmark for validation and test SMAPE, WAPE and absolute bias.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
