"""Saved pipeline, forecast inputs and Streamlit smoke tests."""

import hashlib
import json
import shutil

import joblib
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.ensemble import HistGradientBoostingRegressor
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

from src import data, predict
from src.data import HORIZON, INPUTS, ROOT
from src.feature_engineering import supervised_partition
from src.predict import SCHEMA_VERSION, forecast_dates, load_model, predict_demand
from src.train import fitted_pipeline


@pytest.fixture(scope="module")
def saved_model(panel, tmp_path_factory):
    directory = tmp_path_factory.mktemp("forecast")
    model_path = directory / "models" / "final_pipeline.joblib"
    model_path.parent.mkdir()
    sales_path = directory / "sales.csv"
    panel.to_csv(sales_path, index=False)
    snapshot, features, target = supervised_partition(panel)
    with threadpool_limits(limits=1):
        regressor = HistGradientBoostingRegressor(max_iter=12, early_stopping=False).fit(features, target)
    pipeline = fitted_pipeline(snapshot, regressor)
    joblib.dump({"schema_version": SCHEMA_VERSION, "run_id": "smoke", "pipeline": pipeline}, model_path)
    return model_path, sales_path, pipeline


@pytest.fixture
def dashboard_reports(saved_model, tmp_path, monkeypatch):
    model_path, sales_path, _ = saved_model
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    shutil.copyfile(model_path, model_dir / model_path.name)
    monkeypatch.setattr(predict, "MODEL_PATH", model_dir / model_path.name)
    monkeypatch.setattr(data, "DATA_PATH", sales_path)
    reports = tmp_path / "reports"
    reports.mkdir()
    return reports


def test_forecast_spans_calendar_boundaries():
    dates = forecast_dates(pd.Timestamp("2019-12-31"))
    assert len(dates) == HORIZON
    assert dates[0] == pd.Timestamp("2020-01-01")
    assert pd.Timestamp("2020-02-29") in dates
    assert dates[-1] == pd.Timestamp("2020-03-30")


def test_model_load_and_prediction_shape(saved_model):
    model_path, _, fitted = saved_model
    restored, run_id = load_model(model_path)
    with threadpool_limits(limits=1):
        prediction = predict_demand(restored, 2, 4)
        expected = predict_demand(fitted, 2, 4)
    assert run_id == "smoke"
    assert prediction.shape == (90, 4)
    assert prediction.columns.tolist() == [*INPUTS, "forecast"]
    assert (prediction.forecast >= 0).all()
    assert_frame_equal(prediction, expected)


@pytest.mark.parametrize("store,item,days", [(0, 1, 90), (True, 1, 90), (2, "4", 90), (1, 4, 90), (2, 4, 91)])
def test_invalid_forecast_requests(saved_model, store, item, days):
    _, _, pipeline = saved_model
    with pytest.raises(ValueError):
        predict_demand(pipeline, store, item, days)


def test_missing_and_invalid_model_file(tmp_path):
    path = tmp_path / "model.joblib"
    with pytest.raises(FileNotFoundError):
        load_model(path)
    joblib.dump({"unrelated": True}, path)
    with pytest.raises(ValueError, match="Train a new model"):
        load_model(path)


def test_streamlit_starts_with_setup_message(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "absent.joblib")
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert "Train" in app.info[0].value


def test_streamlit_uses_local_pipeline_and_filters_valid_items(saved_model, monkeypatch):
    model_path, sales_path, _ = saved_model
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)
    monkeypatch.setattr(data, "DATA_PATH", sales_path)
    with threadpool_limits(limits=1):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.selectbox[0].select(2).run()
        app.selectbox[1].select(4).run()
    assert not app.exception
    assert [selector.value for selector in app.selectbox] == [2, 4]
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    forecast_values = [value for value in chart["data"][1]["y"] if value is not None]
    assert len(forecast_values) == 90
    assert app.get("download_button")[0].proto.label == "Download forecast CSV"


@pytest.mark.parametrize("contents", ["{", "[]"])
def test_streamlit_serves_forecast_when_summary_is_unreadable(dashboard_reports, contents):
    (dashboard_reports / "run.json").write_text(contents, encoding="utf-8")
    with threadpool_limits(limits=1):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert "evaluation summary is unreadable" in app.warning[0].value
    assert app.get("download_button")[0].proto.label == "Download forecast CSV"


def test_streamlit_rejects_comparison_from_another_run(dashboard_reports):
    predictions = dashboard_reports / "test_predictions.csv.gz"
    comparison = dashboard_reports / "model_comparison.csv"
    pd.DataFrame(
        {
            "date": ["2017-06-01"],
            "store": [1],
            "item": [1],
            "actual": [15],
            "forecast": [14],
            "baseline": [13],
        }
    ).to_csv(predictions, index=False)
    expected_comparison = b"model,cv_smape,val_smape,val_wape,test_smape,test_r2\nLightGBM,10,11,12,13,0.9\n"
    comparison.write_bytes(expected_comparison.replace(b",11,", b",99,"))
    (dashboard_reports / "run.json").write_text(
        json.dumps(
            {
                "run_id": "smoke",
                "test_predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
                "comparison_sha256": hashlib.sha256(expected_comparison).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    with threadpool_limits(limits=1):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
    assert not app.exception
    assert any(
        "model_comparison.csv differs from the file recorded" in warning.value for warning in app.warning
    )
    assert app.get("download_button")[0].proto.label == "Download forecast CSV"
