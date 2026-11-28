"""Data checks, descriptive analysis and charts reused by the notebook."""

from pathlib import Path

import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def demand_tables(sales: pd.DataFrame) -> dict[str, pd.Series]:
    """Summarise observed demand at calendar, store and item levels."""
    dates = sales.date.dt
    return {
        "daily": sales.groupby("date").sales.sum(),
        "yearly": sales.groupby(dates.year).sales.mean(),
        "monthly": sales.groupby(dates.month).sales.mean(),
        "weekday": sales.groupby(dates.dayofweek).sales.mean(),
        "weekend": sales.groupby(dates.dayofweek >= 5).sales.mean(),
        "store": sales.groupby("store").sales.mean(),
        "item": sales.groupby("item").sales.mean(),
        "series": sales.groupby(["store", "item"]).sales.mean(),
    }


def demand_summary(sales: pd.DataFrame) -> dict:
    """Compute dataset facts and descriptive insights for the run report."""
    tables = demand_tables(sales)
    monthly, weekday, yearly = tables["monthly"], tables["weekday"], tables["yearly"]
    weekend, series = tables["weekend"], tables["series"]
    complete_years = sales.groupby(sales.date.dt.year).date.nunique()
    yearly = yearly[complete_years >= 365]
    years = int(yearly.index[-1] - yearly.index[0]) if len(yearly) else 0
    return {
        "rows": len(sales),
        "days": int(sales.date.nunique()),
        "stores": int(sales.store.nunique()),
        "items": int(sales.item.nunique()),
        "series": len(series),
        "first_date": str(sales.date.min().date()),
        "last_date": str(sales.date.max().date()),
        "missing_values": int(sales.isna().sum().sum()),
        "duplicate_keys": int(sales.duplicated(["date", "store", "item"]).sum()),
        "zero_sales_rows": int(sales.sales.eq(0).sum()),
        "peak_month": int(monthly.idxmax()),
        "trough_month": int(monthly.idxmin()),
        "peak_to_trough_ratio": float(monthly.max() / monthly.min()) if monthly.min() > 0 else None,
        "peak_weekday": WEEKDAYS[weekday.idxmax()],
        "weekend_uplift_pct": float(100 * (weekend[True] / weekend[False] - 1)) if weekend[False] else None,
        "annual_growth_pct": float(100 * ((yearly.iloc[-1] / yearly.iloc[0]) ** (1 / years) - 1))
        if years and yearly.iloc[0] > 0
        else None,
        "lowest_series_daily_mean": float(series.min()),
        "highest_series_daily_mean": float(series.max()),
    }


def make_figures(sales: pd.DataFrame, directory: Path) -> tuple:
    """Plot volume trend, seasonality and variation by store/item."""
    import matplotlib.pyplot as plt

    tables = demand_tables(sales)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    daily = tables["daily"]
    daily.plot(ax=axes[0, 0], alpha=0.35, color="#087f8c", label="Daily")
    daily.rolling(30).mean().plot(ax=axes[0, 0], color="#183b56", label="30-day mean")
    axes[0, 0].set(title="Observed unit sales", xlabel="", ylabel="Total units")
    axes[0, 0].legend()
    tables["monthly"].plot.bar(ax=axes[0, 1], title="Monthly seasonality", color="#087f8c", rot=0)
    tables["weekday"].set_axis([name[:3] for name in WEEKDAYS]).plot.bar(
        ax=axes[1, 0],
        title="Day-of-week pattern",
        color="#087f8c",
        rot=0,
    )
    sales.assign(month=sales.date.dt.month, weekend=sales.date.dt.dayofweek >= 5).pivot_table(
        index="month",
        columns="weekend",
        values="sales",
        aggfunc="mean",
    ).rename(columns={False: "Weekday", True: "Weekend"}).plot(
        ax=axes[1, 1],
        title="Weekday and weekend demand by month",
        color=["#183b56", "#cd7540"],
    )
    for axis in [axes[0, 1], axes[1, 0], axes[1, 1]]:
        axis.set_ylabel("Units per store-item-day")
    fig.savefig(directory / "eda_seasonality.png", bbox_inches="tight", dpi=140)

    entity_fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    tables["store"].sort_values().plot.barh(ax=axes[0, 0], title="Mean demand by store", color="#087f8c")
    tables["item"].sort_values().tail(12).plot.barh(
        ax=axes[0, 1],
        title="12 highest-volume items",
        color="#087f8c",
    )
    tables["series"].plot.hist(
        ax=axes[1, 0], bins=24, title="Variation across store-item pairs", color="#087f8c"
    )
    axes[1, 0].set_xlabel("Mean units per day")
    tables["yearly"].plot.bar(ax=axes[1, 1], title="Average daily demand by year", color="#087f8c", rot=0)
    for axis in [axes[0, 0], axes[0, 1]]:
        axis.set_xlabel("Units per store-item-day")
    axes[1, 1].set_ylabel("Units per store-item-day")
    entity_fig.savefig(directory / "eda_entities.png", bbox_inches="tight", dpi=140)
    return fig, entity_fig
