"""Data validation, chronological splits and point-in-time features."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data import HORIZON, INPUTS, TARGET, date_folds, holdout_splits, read_sales
from src.feature_engineering import (
    SEASONAL,
    WARMUP_DAYS,
    FeatureEngineer,
    create_calendar_features,
    supervised_partition,
)
from src.predict import forecast_dates


def test_bundled_dataset_is_complete():
    sales = read_sales()
    assert len(sales) == 913_000
    assert sales.store.nunique() == 10
    assert sales.item.nunique() == 50
    assert sales.date.min() == pd.Timestamp("2013-01-01")
    assert sales.date.max() == pd.Timestamp("2017-12-31")


@pytest.mark.parametrize(("invalid", "message"), [("duplicate", "Duplicate"), ("gap", "one row per day")])
def test_read_sales_rejects_invalid_panel(panel, tmp_path, invalid, message):
    bad = pd.concat([panel, panel.iloc[:1]]) if invalid == "duplicate" else panel.iloc[1:]
    path = tmp_path / "invalid.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        read_sales(path)


def test_read_sales_rejects_values_that_would_overflow(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(f"date,store,item,sales\n2017-01-01,1,1,{2**63}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sales must contain signed 64-bit integers"):
        read_sales(path)


def test_holdouts_and_cv_keep_whole_dates_together(panel):
    train, validation, test = holdout_splits(panel)
    assert train.date.max() + pd.Timedelta(days=1) == validation.date.min()
    assert validation.date.max() + pd.Timedelta(days=1) == test.date.min()
    assert validation.date.nunique() == test.date.nunique() == HORIZON
    previous = set()
    folds = list(date_folds(train))
    assert len(folds) == 3
    for history, future in folds:
        assert history.date.max() + pd.Timedelta(days=1) == future.date.min()
        assert future.date.nunique() == HORIZON
        assert (future.groupby("date").size() == 3).all()
        assert previous < set(history.date)
        assert not set(future.date).intersection(test.date)
        previous = set(history.date)


def test_calendar_wraparound_and_weekends():
    frame = pd.DataFrame({"date": pd.to_datetime(["2017-12-31", "2018-01-01"]), "store": 1, "item": 1})
    calendar = create_calendar_features(frame)
    assert calendar.is_weekend.tolist() == [1, 0]
    assert calendar.is_month_end.tolist() == [1, 0]
    assert calendar.is_month_start.tolist() == [0, 1]
    assert np.hypot(calendar.month_sin.diff().iloc[1], calendar.month_cos.diff().iloc[1]) < 0.6


def test_current_and_later_targets_cannot_change_supervised_features(panel):
    start = panel.date.min() + pd.Timedelta(days=WARMUP_DAYS)
    first_block = panel.date.between(start, start + pd.Timedelta(days=HORIZON - 1))
    mutated = panel.copy()
    mutated.loc[mutated.date >= start, TARGET] += 100_000
    _, clean, target = supervised_partition(panel)
    _, changed, modified_target = supervised_partition(mutated)
    indices = panel.index[first_block]
    assert_frame_equal(clean.loc[indices], changed.loc[indices])
    assert (target.loc[indices] != modified_target.loc[indices]).all()
    assert not clean.iloc[3 * HORIZON :].equals(changed.iloc[3 * HORIZON :])


def test_train_and_inference_features_match_at_same_origin(panel):
    warmup_end = panel.date.min() + pd.Timedelta(days=WARMUP_DAYS - 1)
    history, future = panel[panel.date <= warmup_end], panel[panel.date > warmup_end].iloc[: 3 * HORIZON]
    snapshot = FeatureEngineer().fit(history[INPUTS], history[TARGET])
    _, trained_features, _ = supervised_partition(pd.concat([history, future]))
    assert_frame_equal(trained_features, snapshot.transform(future[INPUTS]))
    reordered = future[INPUTS].iloc[::-1]
    assert_frame_equal(snapshot.transform(reordered), trained_features.iloc[::-1])
    assert np.isfinite(trained_features).all().all()


def test_all_seasonal_values_precede_origin_and_use_same_weekday(panel):
    origin = panel.date.max()
    snapshot = FeatureEngineer().fit(panel[INPUTS], panel[TARGET])
    dates = forecast_dates(origin)
    future = pd.DataFrame({"date": dates, "store": 2, "item": 4})
    features = snapshot.transform(future)
    history = panel[(panel.store == 2) & (panel.item == 4)].set_index("date").sales
    for day, estimate in zip(dates, features[SEASONAL], strict=True):
        previous_dates = [day - pd.Timedelta(days=lag) for lag in [350, 357, 364, 371, 378]]
        assert all(previous < origin and previous.dayofweek == day.dayofweek for previous in previous_dates)
        assert estimate == pytest.approx(history.loc[previous_dates].mean())
    with pytest.raises(ValueError, match="1 to 90"):
        snapshot.transform(future.assign(date=origin))
