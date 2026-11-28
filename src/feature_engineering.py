"""Build calendar features and historical demand features as of a forecast origin."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.data import HORIZON, INPUTS, TARGET

PAIR = ["store", "item"]
SEASONAL_LAGS = (350, 357, 364, 371, 378)
YEAR_LAG = 364
RECENT_DAYS = 90
WARMUP_DAYS = YEAR_LAG + RECENT_DAYS
AGGREGATES = {
    "store_item_mean": PAIR,
    "store_item_dow_mean": [*PAIR, "dayofweek"],
    "item_month_mean": ["item", "month"],
    "store_month_mean": ["store", "month"],
}
SEASONAL = "prior_year_seasonal_mean"


def create_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive known-in-advance date features and cyclical encodings."""
    result = frame[PAIR].copy()
    dates = pd.to_datetime(frame["date"])
    calendar = dates.dt
    result["year"] = calendar.year
    result["month"] = calendar.month
    result["day"] = calendar.day
    result["dayofweek"] = calendar.dayofweek
    result["dayofyear"] = calendar.dayofyear
    result["weekofyear"] = calendar.isocalendar().week.astype(int)
    result["is_weekend"] = (calendar.dayofweek >= 5).astype(int)
    result["is_month_start"] = calendar.is_month_start.astype(int)
    result["is_month_end"] = calendar.is_month_end.astype(int)
    for name, values, period in (
        ("month", calendar.month, 12),
        ("dow", calendar.dayofweek, 7),
        ("doy", calendar.dayofyear, 365.25),
    ):
        result[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
        result[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
    return result


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """Store a frozen snapshot of history for the next 90 calendar days."""

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("FeatureEngineer requires y to learn demand statistics.")
        history = X[INPUTS].assign(sales=np.asarray(y, dtype=float))
        dates = pd.to_datetime(history.date)
        history = history.assign(date=dates, month=dates.dt.month, dayofweek=dates.dt.dayofweek)
        self.origin_ = dates.max()
        self.global_mean_ = float(history.sales.mean())
        self.aggregates_ = {name: history.groupby(keys)[TARGET].mean() for name, keys in AGGREGATES.items()}
        recent_start = self.origin_ - pd.Timedelta(days=WARMUP_DAYS - 1)
        recent = history.loc[dates >= recent_start].pivot(index="date", columns=PAIR, values=TARGET)
        if len(recent) < WARMUP_DAYS or recent.isna().any().any():
            raise ValueError(f"Feature snapshots need {WARMUP_DAYS} complete days of history.")
        self.pairs_ = recent.columns
        self.recent_mean_ = recent.iloc[-RECENT_DAYS:].mean().to_numpy()
        previous_mean = recent.iloc[:RECENT_DAYS].mean().to_numpy()
        self.year_ratio_ = np.divide(
            self.recent_mean_, previous_mean, out=np.ones_like(previous_mean), where=previous_mean > 0
        )
        self.seasonal_sales_ = recent.iloc[-max(SEASONAL_LAGS) :].to_numpy(dtype=np.float32, copy=True)
        self.seasonal_start_ = recent.index[-max(SEASONAL_LAGS)]
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):
        """Prevent the standard sklearn training path from using in-sample statistics."""
        raise ValueError("Use supervised_partition to fit with point-in-time training features.")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "origin_")
        dates = pd.to_datetime(X["date"])
        lead = (dates - self.origin_).dt.days.to_numpy()
        if dates.isna().any() or not ((lead >= 1) & (lead <= HORIZON)).all():
            raise ValueError(f"Feature dates must be 1 to {HORIZON} days after {self.origin_.date()}.")
        features = create_calendar_features(X)
        pair_indices = self.pairs_.get_indexer(pd.MultiIndex.from_frame(features[PAIR]))
        if (pair_indices < 0).any():
            raise ValueError("Each store-item pair must be present in the fitted history.")

        for name, keys in AGGREGATES.items():
            index = pd.MultiIndex.from_frame(features[keys])
            features[name] = self.aggregates_[name].reindex(index).to_numpy()
        features[list(AGGREGATES)] = features[list(AGGREGATES)].fillna(self.global_mean_)
        day_indices = (dates - self.seasonal_start_).dt.days.to_numpy()
        prior = self.seasonal_sales_[day_indices[:, None] - np.asarray(SEASONAL_LAGS), pair_indices[:, None]]
        features[SEASONAL] = prior.mean(axis=1)
        features["recent_90d_mean"] = self.recent_mean_[pair_indices]
        features["year_over_year_ratio"] = self.year_ratio_[pair_indices]
        features["trend_adjusted_seasonal_mean"] = features[SEASONAL] * features["year_over_year_ratio"]
        return features.astype("float32")


def supervised_partition(history: pd.DataFrame) -> tuple[FeatureEngineer, pd.DataFrame, pd.Series]:
    """Build supervised rows in 90-day blocks using only pre-block history.

    The anchor depends only on the first date. Extending the partition therefore
    preserves the timestamp and feature values of already constructed rows.
    The returned snapshot is fitted on the entire partition for the next forecast.
    """
    next_start = history.date.min() + pd.Timedelta(days=WARMUP_DAYS)
    if next_start > history.date.max():
        raise ValueError(f"Training needs more than {WARMUP_DAYS} days of history.")
    features, targets = [], []
    step = pd.Timedelta(days=HORIZON)
    while next_start <= history.date.max():
        past = history[history.date < next_start]
        block = history[(history.date >= next_start) & (history.date < next_start + step)]
        snapshot = FeatureEngineer().fit(past[INPUTS], past[TARGET])
        features.append(snapshot.transform(block[INPUTS]))
        targets.append(block[TARGET])
        next_start += step
    final_snapshot = FeatureEngineer().fit(history[INPUTS], history[TARGET])
    return final_snapshot, pd.concat(features), pd.concat(targets)
