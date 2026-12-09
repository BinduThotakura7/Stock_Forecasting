import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="Stock Forecasting",
    layout="wide",
)

st.title("Utilities and Healthcare Stock Forecasting")
st.caption("COMP-670 Big Data project — BINDU THOTAKURA")

selection_path = REPORTS / "selection.json"
if selection_path.exists():
    selection = json.loads(selection_path.read_text())
    st.write("Selected model:", selection["selected_model"])

cost = st.sidebar.selectbox(
    "Assumed transaction cost per side, in basis points",
    [0, 10, 25],
    index=1,
)

if st.button("Refresh saved results"):
    st.rerun()


def read_csv(relative_path):
    path = ROOT / relative_path
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def show_table(title, relative_path):
    st.subheader(title)
    frame = read_csv(relative_path)
    if frame.empty:
        st.info("No saved results available yet.")
    else:
        st.dataframe(frame)
    return frame


def show_paper(title, daily_path, summary_path):
    st.subheader(title)

    summary = read_csv(summary_path)
    daily = read_csv(daily_path)

    if summary.empty or daily.empty:
        st.info("No completed paper-simulation results available yet.")
        return

    st.caption(
        "Intraday open-to-close simulation. "
        "Each selected asset receives 50% weight. "
        "Unused capital stays in cash with assumed zero yield."
    )

    st.dataframe(
        summary.loc[summary["cost_per_side_bps"] == cost]
    )

    view = daily.loc[
        daily["cost_per_side_bps"] == cost
    ].copy()
    view["target_date"] = pd.to_datetime(view["target_date"])

    curves = view.set_index("target_date")[
        ["selected_equity", "sector_equity", "equal_weight_equity"]
    ]

    st.line_chart((curves - 1) * 100)
    st.caption("Chart values are cumulative returns in percent.")


show_table(
    "2025 validation",
    "reports/model_validation.csv",
)

show_table(
    "2026 historical test",
    "reports/historical_test.csv",
)

show_table(
    "Historical test by symbol",
    "reports/historical_test_by_symbol.csv",
)

show_paper(
    "Historical paper simulation",
    "reports/paper_daily.csv",
    "reports/paper_summary.csv",
)

show_table(
    "Daily collection audit",
    "reports/collection_audit.csv",
)

signals = show_table(
    "Latest signals",
    "data/signals/latest.csv",
)

if not signals.empty:
    st.write("Feature session:", signals["session_date"].iloc[0])
    st.write("Target session:", signals["target_date"].iloc[0])
    st.write("Forecast timing:", signals["forecast_type"].iloc[0])
    st.write("Issued at UTC:", signals["issued_at_utc"].iloc[0])

    if not signals["selected"].any():
        st.info("The current paper allocation stays entirely in cash.")

show_table(
    "Completed advance-forecast evaluation",
    "reports/forward_metrics.csv",
)

show_paper(
    "Advance-forecast paper simulation",
    "reports/forward_paper_daily.csv",
    "reports/forward_paper_summary.csv",
)

st.subheader("Spark processing benchmark")

benchmark_files = sorted(
    REPORTS.glob("spark_benchmark_w*_r*.csv")
)

if benchmark_files:
    benchmark = pd.concat(
        [pd.read_csv(path) for path in benchmark_files],
        ignore_index=True,
    )

    summary = benchmark.groupby(
        ["workers", "requested_rows", "actual_rows"],
        as_index=False,
    ).agg(
        median_seconds=("seconds", "median"),
        minimum_seconds=("seconds", "min"),
        repetitions=("seconds", "count"),
        output_bytes=("output_bytes", "first"),
    )

    st.dataframe(summary)
    st.caption(
        "Replay rows measure processing behavior. "
        "They are excluded from financial model evaluation."
    )
else:
    st.info("Run the Spark benchmark commands to populate this section.")

st.header("Forecast versus actual by stock")

forecast_files = sorted(
    (ROOT / "data/model_comparison/forecasts").glob("*.csv")
)

if forecast_files:
    saved = pd.read_csv(forecast_files[-1])
    saved["predicted_return_pct"] = saved["prediction"] * 100

    st.subheader("Latest recorded advance forecasts")
    st.dataframe(saved[[
        "target_date",
        "symbol",
        "model",
        "issued_at_utc",
        "predicted_return_pct",
    ]])

evaluation = st.selectbox(
    "Evaluation type",
    [
        "Retrospective comparison",
        "Recorded advance forecasts",
    ],
)

if evaluation == "Retrospective comparison":
    prefix = "retrospective_comparison"
    st.info(
        "Historical simulation generated after the outcomes. "
        "These are not forecasts recorded before the market opened."
    )
else:
    prefix = "model_comparison"
    st.caption(
        "Only forecasts saved before the target session opened "
        "are evaluated here."
    )

comp = read_csv(
    f"reports/{prefix}_predictions_vs_actual.csv"
)

if comp.empty:
    st.info(
        "No completed results for this evaluation type yet."
    )
else:
    st.subheader("Overall model errors")
    st.dataframe(
        read_csv(f"reports/{prefix}_overall.csv")
    )

    st.subheader("Lowest observed MAE for each stock")
    st.dataframe(
        read_csv(f"reports/{prefix}_best_by_stock.csv")
    )

    symbol = st.selectbox(
        "Choose a stock",
        sorted(comp["symbol"].unique()),
    )

    stock_errors = read_csv(
        f"reports/{prefix}_by_stock.csv"
    )

    if not stock_errors.empty:
        st.subheader(f"Model errors for {symbol}")
        st.dataframe(
            stock_errors.loc[
                stock_errors["symbol"].eq(symbol)
            ]
        )

    view = comp.loc[comp["symbol"].eq(symbol)].copy()
    view["target_date"] = pd.to_datetime(
        view["target_date"]
    )

    st.write(
        "Completed target sessions:",
        view["target_date"].nunique(),
    )

    st.dataframe(view[[
        "target_date",
        "model",
        "predicted_return_pct",
        "actual_return_pct",
        "actual_open",
        "actual_close",
        "absolute_error_bps",
    ]])

    choices = st.multiselect(
        "Models to chart",
        sorted(view["model"].unique()),
        default=[
            "zero_return",
            "ridge_alpha_10",
            "forest_depth_3_leaf_20",
        ],
    )

    curves = view.pivot(
        index="target_date",
        columns="model",
        values="predicted_return_pct",
    )

    actual = (
        view.drop_duplicates("target_date")
        .set_index("target_date")["actual_return_pct"]
        .rename("Actual")
    )

    st.line_chart(
        curves[choices].join(actual).sort_index()
    )

    st.caption(
        "Returns are shown in percent. "
        "Lowest MAE describes this short sample. "
        "Ties use the fixed candidate order. "
        "Transaction-cost settings apply to "
        "the paper-simulation panels."
    )