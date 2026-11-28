"""Load and validate the daily store-item panel."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sales.csv.gz"
INPUTS = ["date", "store", "item"]
TARGET = "sales"
HORIZON = 90
SEED = 42


def read_sales(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the bundled dataset or a compatible, complete daily sales panel."""
    sales = pd.read_csv(path, usecols=[*INPUTS, TARGET])
    sales["date"] = pd.to_datetime(sales["date"], format="%Y-%m-%d", errors="raise")
    if sales.empty or sales.isna().any().any():
        raise ValueError("Sales data must contain rows with complete dates, IDs and sales.")
    for column in ["store", "item", TARGET]:
        values = pd.to_numeric(sales[column], errors="raise")
        minimum = 0 if column == TARGET else 1
        if not (
            np.isfinite(values) & (values == np.floor(values)) & (values >= minimum) & (values < 2**63)
        ).all():
            raise ValueError(f"{column} must contain signed 64-bit integers of at least {minimum}.")
        sales[column] = values.astype("int64")
    if sales.duplicated(INPUTS).any():
        raise ValueError("Duplicate store-item dates are not allowed.")
    n_days = (sales.date.max() - sales.date.min()).days + 1
    n_pairs = len(sales[["store", "item"]].drop_duplicates())
    if len(sales) != n_days * n_pairs:
        raise ValueError("Every observed store-item pair must have one row per day.")
    return sales.sort_values(INPUTS, ignore_index=True)


def holdout_splits(sales: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reserve the last two 90-day windows for validation and test."""
    dates = pd.DatetimeIndex(sales.date.unique()).sort_values()
    if len(dates) <= 2 * HORIZON:
        raise ValueError("Need more than 180 distinct dates for the holdout splits.")
    train_end, val_end = dates[-2 * HORIZON - 1], dates[-HORIZON - 1]
    return (
        sales[sales.date <= train_end],
        sales[(sales.date > train_end) & (sales.date <= val_end)],
        sales[sales.date > val_end],
    )


def date_folds(training: pd.DataFrame, n_splits: int = 3):
    """Expand training over unique dates, keeping each date's rows together."""
    dates = pd.DatetimeIndex(training.date.unique()).sort_values()
    for history, future in TimeSeriesSplit(n_splits=n_splits, test_size=HORIZON).split(dates):
        yield (
            training[training.date <= dates[history[-1]]],
            training[training.date.isin(dates[future])],
        )
