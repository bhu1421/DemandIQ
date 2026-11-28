"""Streamlit demand planner powered by the locally fitted forecasting pipeline."""

import hashlib
import json
from calendar import month_name
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data import DATA_PATH, read_sales
from src.evaluate import BASELINE
from src.predict import MODEL_PATH, load_model, predict_demand

REPORTS = MODEL_PATH.parent.parent / "reports"
ACTUAL, FORECAST, REFERENCE = "#243b53", "#087f8c", "#bb6738"


@st.cache_data
def cached_history(path: Path, version: int) -> pd.DataFrame:
    return read_sales(path)


@st.cache_resource
def cached_model(path: Path, version: int):
    return load_model(path)


@st.cache_data
def cached_report(path: Path, version: int, fingerprint: str | None) -> pd.DataFrame:
    if fingerprint is None:
        return pd.read_csv(path)
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != fingerprint:
        raise ValueError(f"{path.name} differs from the file recorded for this training run.")
    compression = "gzip" if path.suffix == ".gz" else None
    return pd.read_csv(BytesIO(contents), compression=compression)


def read_report(name: str, fingerprint: str | None = None) -> pd.DataFrame:
    path = REPORTS / name
    return cached_report(path, path.stat().st_mtime_ns, fingerprint)


def demand_chart(data: pd.DataFrame, series: dict, *, cutover=None) -> None:
    fig = go.Figure()
    for column, (label, color, dash) in series.items():
        fig.add_scatter(
            x=data["date"],
            y=data[column],
            name=label,
            mode="lines",
            line={"color": color, "dash": dash, "width": 2},
            hovertemplate="%{y:,.1f} units<extra>%{fullData.name}</extra>",
        )
    if cutover is not None:
        fig.add_vline(x=cutover, line_dash="dot", line_color="#7b8794")
    fig.update_layout(
        height=360,
        margin={"l": 8, "r": 14, "t": 18, "b": 8},
        yaxis_title="Daily units",
        legend={"orientation": "h", "y": 1.14},
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)


def show_forecast(history: pd.DataFrame, forecast: pd.DataFrame, origin: pd.Timestamp) -> None:
    recent = history.tail(180).rename(columns={"sales": "actual"})
    recent_average = history.tail(90).sales.mean()
    cols = st.columns(3)
    cols[0].metric("Forecast units", f"{forecast.forecast.sum():,.0f}")
    cols[1].metric("Average daily forecast", f"{forecast.forecast.mean():,.1f}")
    delta = f"{100 * (forecast.forecast.mean() / recent_average - 1):+.1f}%" if recent_average > 0 else None
    cols[2].metric(
        "Last 90 days · daily average",
        f"{recent_average:,.1f}",
        delta,
        delta_color="off",
        help="Delta compares forecast and observed daily averages.",
    )
    demand_chart(
        pd.concat([recent, forecast], ignore_index=True),
        {"actual": ("Observed", ACTUAL, "solid"), "forecast": ("Forecast", FORECAST, "solid")},
        cutover=origin,
    )
    st.download_button(
        "Download forecast CSV",
        forecast.to_csv(index=False),
        file_name=f"forecast-store-{int(forecast.store.iloc[0])}-item-{int(forecast.item.iloc[0])}.csv",
        mime="text/csv",
    )
    with st.expander("Full sales history"):
        demand_chart(history, {"sales": ("Observed", ACTUAL, "solid")})


def show_performance(metadata: dict, store: int, item: int) -> None:
    predictions = read_report("test_predictions.csv.gz", metadata["test_predictions_sha256"])
    table = read_report("model_comparison.csv", metadata["comparison_sha256"])
    test = metadata["windows"]["test"]
    model = metadata["model"]
    score = metadata["test_metrics"][model]
    baseline = metadata["test_metrics"][BASELINE]
    st.caption(f"Held-out dates {test['start']} to {test['end']} · {test['rows']:,} store-item days")
    cols = st.columns(4)
    for col, label, metric in zip(
        cols,
        ["SMAPE", "WAPE", "MAE", "Signed bias"],
        ["smape", "wape", "mae", "bias_pct"],
        strict=True,
    ):
        unit = " units" if metric == "mae" else "%"
        col.metric(
            label,
            f"{score[metric]:,.2f}{unit}",
            f"Baseline {baseline[metric]:.2f}{unit}",
            delta_color="off",
        )
    subset = predictions[(predictions["store"] == store) & (predictions["item"] == item)]
    st.subheader("Actual vs. forecast for this store and item")
    demand_chart(
        subset,
        {
            "actual": ("Actual", ACTUAL, "solid"),
            "forecast": (model, FORECAST, "solid"),
            "baseline": ("Seasonal baseline", REFERENCE, "dash"),
        },
    )
    st.subheader("Model comparison")
    names = {
        "model": "Model",
        "cv_smape": "CV SMAPE %",
        "val_smape": "Validation SMAPE %",
        "val_wape": "Validation WAPE %",
        "test_smape": "Test SMAPE %",
        "test_r2": "Test R²",
    }
    st.dataframe(table[list(names)].rename(columns=names).round(3), hide_index=True, use_container_width=True)
    with st.expander("Store and item test errors"):
        for name, value in [("store", store), ("item", item)]:
            errors = read_report(f"errors_by_{name}.csv")
            st.write(f"{name.title()} {value}")
            columns = ["rows", "mae", "rmse", "smape", "wape", "r2", "bias_pct"]
            st.dataframe(
                errors.loc[errors[name] == value, columns].round(3), hide_index=True, use_container_width=True
            )


def show_drivers() -> None:
    st.subheader("Forecast drivers")
    st.caption("TreeSHAP contributions are measured on a sample from the held-out evaluation window.")
    features = read_report("feature_importance.csv")
    st.bar_chart(features.head(10), x="feature", y="mean_abs_shap", horizontal=True, color=FORECAST)
    with st.expander("SHAP distribution, individual example and permutation importance"):
        for name in ["shap_summary", "shap_waterfall", "permutation_importance"]:
            path = REPORTS / "figures" / f"{name}.png"
            if path.is_file():
                st.image(str(path), use_container_width=True)


def show_planning(metadata: dict, history: pd.DataFrame, forecast: pd.DataFrame) -> None:
    eda = metadata["data_quality_and_eda"]
    st.subheader("Demand planning")
    st.write(
        f"Across the observed panel, {month_name[eda['peak_month']]} had the highest average daily sales "
        f"and {eda['peak_weekday']} was the busiest day of the week. Use those patterns to review "
        "staffing and supplier capacity before peak periods."
    )
    if eda["weekend_uplift_pct"] is not None:
        st.write(f"Weekend sales averaged {eda['weekend_uplift_pct']:.1f}% above weekday sales.")
    monthly = forecast.groupby(forecast.date.dt.to_period("M")).forecast.agg(["sum", "size"])
    monthly.index = monthly.index.astype(str)
    monthly.columns = ["Forecast units", "Days covered"]
    st.dataframe(monthly.round({"Forecast units": 1}), use_container_width=True)
    avg = history.groupby(history.date.dt.dayofweek).sales.mean()
    if len(avg) == 7:
        st.write(
            f"This store-item pair averaged {avg.max():.1f} units on its busiest weekday "
            f"and {avg.min():.1f} on its quietest."
        )
    st.caption("Review point forecasts alongside lead times, available inventory and service-level targets.")


def main() -> None:
    st.set_page_config(page_title="Retail demand planner", layout="wide")
    st.title("Retail demand planner")
    if not MODEL_PATH.is_file():
        st.info("Train the forecasting pipeline to open the planner.")
        st.code("uv run --locked python -m src.train", language="bash")
        st.stop()

    try:
        pipeline, run_id = cached_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
        history = cached_history(DATA_PATH, DATA_PATH.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    origin = pipeline.named_steps["features"].origin_
    metadata_path = REPORTS / "run.json"
    metadata = {}
    try:
        summary = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("Expected a JSON object.")
        metadata = summary
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        st.warning("The evaluation summary is unreadable. Run training to regenerate it.")
    pairs = pipeline.named_steps["features"].pairs_.to_frame(index=False)
    with st.sidebar:
        st.header("Forecast selection")
        store = st.selectbox(
            "Store", sorted(pairs.store.unique()), format_func=lambda value: f"Store {value}"
        )
        items = pairs.loc[pairs.store == store, "item"].sort_values()
        item = st.selectbox("Product", items, format_func=lambda value: f"Item {value}")
        st.caption(f"Forecast origin · {origin.date()}")

    hist = history[(history.store == store) & (history.item == item) & (history.date <= origin)]
    forecast = predict_demand(pipeline, store, item)
    st.caption(f"Store {store} · Item {item} · {forecast.date.min().date()} to {forecast.date.max().date()}")
    forecast_tab, performance_tab, driver_tab, planning_tab = st.tabs(
        ["90-day forecast", "Model performance", "Explainability", "Planning insights"],
    )
    with forecast_tab:
        show_forecast(hist, forecast, origin)
    if metadata.get("run_id") != run_id:
        for tab in [performance_tab, driver_tab, planning_tab]:
            with tab:
                st.info("Run training to generate evaluation reports for this model.")
        return

    for tab, render in [
        (performance_tab, lambda: show_performance(metadata, store, item)),
        (driver_tab, show_drivers),
        (planning_tab, lambda: show_planning(metadata, hist, forecast)),
    ]:
        with tab:
            try:
                render()
            except FileNotFoundError:
                st.info("Run training to regenerate the full set of evaluation reports.")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.warning(f"Unable to display this report. {exc}")


main()
