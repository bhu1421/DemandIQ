"""Tune, evaluate, explain and persist the 90-day forecasting pipeline."""

import argparse
import hashlib
import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from time import perf_counter
from uuid import uuid4

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data import DATA_PATH, HORIZON, INPUTS, ROOT, SEED, TARGET, date_folds, holdout_splits, read_sales
from src.eda import demand_summary
from src.evaluate import (
    BASELINE,
    holdout_predictions,
    metrics,
    smape,
    write_diagnostics,
    write_explainability,
)
from src.feature_engineering import (
    RECENT_DAYS,
    SEASONAL,
    SEASONAL_LAGS,
    WARMUP_DAYS,
    FeatureEngineer,
    supervised_partition,
)
from src.predict import SCHEMA_VERSION, nonnegative

LOG = logging.getLogger(__name__)


def candidates(threads: int) -> dict:
    """Small explicit search spaces for the three retained boosting algorithms."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "LightGBM": (
            LGBMRegressor(random_state=SEED, n_jobs=threads, verbosity=-1),
            [
                {"n_estimators": 180, "learning_rate": 0.08, "num_leaves": 23, "min_child_samples": 80},
                {"n_estimators": 260, "learning_rate": 0.05, "num_leaves": 39, "min_child_samples": 100},
                {"n_estimators": 220, "learning_rate": 0.07, "num_leaves": 55, "min_child_samples": 160},
            ],
        ),
        "XGBoost": (
            XGBRegressor(random_state=SEED, n_jobs=threads, tree_method="hist", verbosity=0),
            [
                {"n_estimators": 180, "learning_rate": 0.08, "max_depth": 4, "min_child_weight": 60},
                {"n_estimators": 260, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 100},
                {"n_estimators": 220, "learning_rate": 0.07, "max_depth": 6, "min_child_weight": 140},
            ],
        ),
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(random_state=SEED, early_stopping=False),
            [
                {"max_iter": 180, "learning_rate": 0.08, "max_leaf_nodes": 23, "min_samples_leaf": 80},
                {"max_iter": 260, "learning_rate": 0.05, "max_leaf_nodes": 39, "min_samples_leaf": 100},
                {"max_iter": 220, "learning_rate": 0.07, "max_leaf_nodes": 55, "min_samples_leaf": 160},
            ],
        ),
    }


def describe_window(frame: pd.DataFrame) -> dict:
    return {"start": str(frame.date.min().date()), "end": str(frame.date.max().date()), "rows": len(frame)}


def tune(train: pd.DataFrame, choices: dict) -> pd.DataFrame:
    """Search each candidate on exactly the same expanding-origin folds."""
    rows = []
    for fold, (history, holdout) in enumerate(date_folds(train), start=1):
        LOG.info("CV fold %d: origin %s, forecast through %s", fold, history.date.max(), holdout.date.max())
        snapshot, features, target = supervised_partition(history)
        future = snapshot.transform(holdout[INPUTS])
        window = {
            "fold": fold,
            "train_end": str(snapshot.origin_.date()),
            "forecast_start": str(holdout.date.min().date()),
            "forecast_end": str(holdout.date.max().date()),
            "fit_rows": len(target),
        }
        rows.append(
            {
                **window,
                "model": BASELINE,
                "configuration": 0,
                "parameters": "{}",
                "smape": smape(holdout[TARGET], future[SEASONAL]),
                "fit_seconds": 0.0,
            }
        )
        for name, (regressor, grid) in choices.items():
            for config, params in enumerate(grid, start=1):
                start = perf_counter()
                fitted = clone(regressor).set_params(**params).fit(features, target)
                fit_seconds = perf_counter() - start
                score = smape(holdout[TARGET], nonnegative(fitted.predict(future)))
                rows.append(
                    {
                        **window,
                        "model": name,
                        "configuration": config,
                        "parameters": json.dumps(params),
                        "smape": score,
                        "fit_seconds": fit_seconds,
                    }
                )
                LOG.info("%s config %d: SMAPE %.4f in %.1fs", name, config, score, fit_seconds)
    return pd.DataFrame(rows)


def fitted_pipeline(snapshot: FeatureEngineer, regressor) -> Pipeline:
    """Combine the origin snapshot and regressor fitted on past-only examples."""
    return Pipeline([("features", snapshot), ("regressor", regressor)])


def publish_artifact(source: Path, destination: Path) -> None:
    """Atomically publish a file with the destination folder's permissions."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(prefix=".publish-", dir=destination.parent)
    os.close(descriptor)
    sibling = Path(name)
    try:
        shutil.copyfile(source, sibling)
        os.replace(sibling, destination)
    finally:
        sibling.unlink(missing_ok=True)


def _validation(train: pd.DataFrame, validation: pd.DataFrame, cv: pd.DataFrame, choices: dict):
    snapshot, features, target = supervised_partition(train)
    future = snapshot.transform(validation[INPUTS])
    results, selected = [], {}
    for name, trials in cv.groupby("model", sort=False):
        means = trials.groupby("configuration").smape.mean()
        winner = means.idxmin()
        params = json.loads(trials.loc[trials.configuration == winner, "parameters"].iloc[0])
        start = perf_counter()
        if name == BASELINE:
            forecast = future[SEASONAL]
        else:
            estimator = clone(choices[name][0]).set_params(**params)
            estimator.fit(features, target)
            selected[name] = clone(estimator)
            forecast = nonnegative(estimator.predict(future))
        results.append(
            {
                "model": name,
                "configuration": int(winner),
                "cv_smape": float(means.loc[winner]),
                "training_seconds": float(trials.fit_seconds.sum() + perf_counter() - start),
                **{f"val_{key}": value for key, value in metrics(validation[TARGET], forecast).items()},
            }
        )
    comparison = pd.DataFrame(results).sort_values(["val_smape", "model"]).reset_index(drop=True)
    champion = str(comparison.loc[comparison.model != BASELINE, "model"].iloc[0])
    return comparison, champion, selected


def _log_experiments(
    out: Path, stage: Path, cv: pd.DataFrame, comparison: pd.DataFrame, metadata: dict
) -> None:
    import mlflow

    mlflow.set_tracking_uri((out / "mlruns").as_uri())
    mlflow.set_experiment("retail-demand-forecasting")
    for row in comparison.to_dict("records"):
        name = row["model"]
        folds = cv[(cv.model == name) & (cv.configuration == row["configuration"])]
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"forecast_run": metadata["run_id"], "champion": name == metadata["model"]})
            mlflow.log_params(json.loads(folds.parameters.iloc[0]))
            mlflow.log_params(
                {
                    "forecast_days": HORIZON,
                    "seed": SEED,
                    "train_end": metadata["windows"]["train"]["end"],
                    "validation_end": metadata["windows"]["validation"]["end"],
                    "data_sha256": metadata["data_sha256"],
                }
            )
            mlflow.log_dict(metadata["features"], "feature_config.json")
            mlflow.log_metrics({f"cv_fold_{fold.fold}_smape": fold.smape for fold in folds.itertuples()})
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in row.items()
                    if key not in {"model", "configuration"} and pd.notna(value)
                }
            )
            if name == metadata["model"]:
                mlflow.log_metrics(metadata["refit_seconds"])
                mlflow.log_artifact(str(stage / "models" / "final_pipeline.joblib"), "models")
                mlflow.log_artifact(str(stage / "evaluation_pipeline.joblib"), "models")
                mlflow.log_artifacts(str(stage / "reports"), "reports")


def run_training(data: Path, output: Path, threads: int = 4) -> dict:
    """Publish artifacts after tuning, evaluation, explanation and tracking succeed."""
    import matplotlib

    matplotlib.use("Agg")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(data.read_bytes()).hexdigest()
    sales = read_sales(data)
    train, validation, test = holdout_splits(sales)
    if train.date.nunique() <= WARMUP_DAYS + 3 * HORIZON:
        raise ValueError(f"Training and evaluation need at least {WARMUP_DAYS + 5 * HORIZON + 1} dates.")
    if validation.sales.sum() <= 0:
        raise ValueError("Validation needs positive total sales for WAPE and bias.")
    choices = candidates(threads)
    LOG.info("Training with %s labeled rows across %s days", len(sales), sales.date.nunique())
    with threadpool_limits(limits=threads), TemporaryDirectory(prefix=".training-", dir=output) as folder:
        stage = Path(folder)
        reports = stage / "reports"
        reports.mkdir()
        (stage / "models").mkdir()
        cv = tune(train, choices)
        comparison, champion, selected = _validation(train, validation, cv, choices)
        LOG.info("Selected %s by validation SMAPE. Starting one-time holdout scoring.", champion)
        if test.sales.sum() <= 0:
            raise ValueError("The final holdout needs positive total sales for WAPE and bias.")
        chosen_config = comparison.loc[comparison.model == champion, "configuration"].iloc[0]
        best_trial = cv[(cv.model == champion) & (cv.configuration == chosen_config)].iloc[0]

        before_test = pd.concat([train, validation])
        start = perf_counter()
        snapshot, features, target = supervised_partition(before_test)
        evaluation_regressor = clone(selected[champion]).fit(features, target)
        evaluation_seconds = perf_counter() - start
        test_features = snapshot.transform(test[INPUTS])
        forecast = nonnegative(evaluation_regressor.predict(test_features))
        baseline = test_features[SEASONAL]
        predictions = holdout_predictions(test, forecast, baseline)
        test_metrics = {champion: metrics(test[TARGET], forecast), BASELINE: metrics(test[TARGET], baseline)}
        for name, scores in test_metrics.items():
            for key, value in scores.items():
                comparison.loc[comparison.model == name, f"test_{key}"] = value
        cv.to_csv(reports / "cv_scores.csv", index=False)
        comparison.to_csv(reports / "model_comparison.csv", index=False)
        write_diagnostics(predictions, reports)
        write_explainability(evaluation_regressor, test_features, test[TARGET], reports)
        joblib.dump(
            fitted_pipeline(snapshot, evaluation_regressor), stage / "evaluation_pipeline.joblib", compress=3
        )

        start = perf_counter()
        deployment_snapshot, features, target = supervised_partition(sales)
        deployment_regressor = clone(selected[champion]).fit(features, target)
        deployment_seconds = perf_counter() - start
        run_id = uuid4().hex
        bundle = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "pipeline": fitted_pipeline(deployment_snapshot, deployment_regressor),
        }
        model = stage / "models" / "final_pipeline.joblib"
        joblib.dump(bundle, model, compress=3)
        metadata = {
            "run_id": run_id,
            "model": champion,
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "data_sha256": fingerprint,
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "windows": {
                "train": describe_window(train),
                "validation": describe_window(validation),
                "test": describe_window(test),
                "deployment_history": describe_window(sales),
            },
            "data_quality_and_eda": demand_summary(sales),
            "features": {
                "columns": features.columns.tolist(),
                "forecast_days": HORIZON,
                "warmup_days": WARMUP_DAYS,
                "origin_block_days": HORIZON,
                "seasonal_lags": list(SEASONAL_LAGS),
                "recent_days": RECENT_DAYS,
            },
            "parameters": json.loads(best_trial.parameters),
            "refit_seconds": {
                "evaluation_refit_seconds": evaluation_seconds,
                "deployment_refit_seconds": deployment_seconds,
            },
            "test_predictions_sha256": hashlib.sha256(
                (reports / "test_predictions.csv.gz").read_bytes()
            ).hexdigest(),
            "comparison_sha256": hashlib.sha256((reports / "model_comparison.csv").read_bytes()).hexdigest(),
            "test_metrics": test_metrics,
        }
        manifest = reports / "run.json"
        manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _log_experiments(output, stage, cv, comparison, metadata)
        for artifact in [*reports.rglob("*"), model]:
            if artifact == manifest or not artifact.is_file():
                continue
            destination = output / artifact.relative_to(stage)
            publish_artifact(artifact, destination)
        publish_artifact(manifest, output / "reports" / "run.json")
    LOG.info("%s test metrics: %s", champion, test_metrics[champion])
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_training(args.data, args.output_dir, args.threads)


if __name__ == "__main__":
    main()
