"""Shared daily panel fixture."""

import pandas as pd
import pytest

from src.data import INPUTS, TARGET


@pytest.fixture(scope="module")
def panel():
    dates = pd.date_range("2015-01-01", periods=1100)
    rows = [
        (day, store, item, 10 * store + item + 5 * (day.dayofweek >= 5) + (day.year - 2015) * 3)
        for day in dates
        for store, item in [(1, 1), (2, 1), (2, 4)]
    ]
    return pd.DataFrame(rows, columns=[*INPUTS, TARGET])
