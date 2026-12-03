import json
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from evaluate_test import (
    ROOT, REPORTS, ASSETS,
    load_selection, predict, save_csv, paper_backtest,
)
from train_models import calculate_metrics


SYMBOLS = ASSETS | {"SPY"}
CENTRAL = ZoneInfo("America/Chicago")

CALENDAR = xcals.get_calendar(
    "XNYS", start="2026-11-01", end="2026-12-31"
)

RENAME = {
    "Date": "session_date",
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}

COLUMNS = ["symbol"] + list(RENAME.values())


def read_day(folder, requested_day):
    raw = pd.read_csv(folder / "bars.csv")
    frame = raw.rename(columns=RENAME).copy()

    frame["symbol"] = frame["symbol"].str.strip().str.upper()
    frame["session_date"] = pd.to_datetime(
        frame["session_date"].astype(str).str[:10]
    )

    if len(frame) != 9 or set(frame["symbol"]) != SYMBOLS:
        raise ValueError("Expected exactly nine known symbols.")

    if frame["symbol"].duplicated().any():
        raise ValueError("Duplicate symbols in daily snapshot.")

    if not frame["session_date"].eq(pd.Timestamp(requested_day)).all():
        raise ValueError("Snapshot contains the wrong session date.")

    prices = ["open", "high", "low", "close", "adj_close"]
    for column in prices + ["volume"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if not np.isfinite(frame[prices + ["volume"]].to_numpy()).all():
        raise ValueError("Missing or infinite price/volume values.")

    invalid = (
        frame[prices].le(0).any(axis=1)
        | frame["volume"].lt(0)
        | frame["volume"].mod(1).ne(0)
        | frame["high"].lt(frame[["open", "low", "close"]].max(axis=1))
        | frame["low"].gt(frame[["open", "close"]].min(axis=1))
    )

    if invalid.any():
        raise ValueError("Invalid price or volume rows.")

    for column in ["dividends", "stock_splits"]:
        if column not in frame:
            frame[column] = 0.0

    return frame[COLUMNS]


def prepare_data():
    now = datetime.now(CENTRAL)
    through = min(now.date(), date(2026, 12, 11))

    manifests = []
    for path in (ROOT / "data/raw/daily").glob("*/manifest.json"):
        record = json.loads(path.read_text())
        record["folder"] = path.parent
        manifests.append(record)

    audit_rows, daily_frames = [], []

    for stamp in pd.date_range("2026-11-12", through):
        day = stamp.date()
        trading_day = CALENDAR.is_session(day.isoformat())
        expected = "complete" if trading_day else "market_closed"

        matches = [
            record for record in manifests
            if record["last_requested_date"] == day.isoformat()
        ]

        successful = [
            record for record in matches
            if record["status"] == expected
        ]

        choices = successful or matches
        record = (
            max(choices, key=lambda r: r["downloaded_at_utc"])
            if choices else None
        )

        pending = (
            day == now.date() and trading_day and now.hour < 18
        )

        status = (
            record["status"] if record
            else "pending" if pending
            else "missing"
        )

        error = ""

        if record and status == expected:
            try:
                if trading_day:
                    frame = read_day(record["folder"], day)
                    if record["rows"] != len(frame) or record["errors"]:
                        raise ValueError("Manifest and CSV disagree.")
                    daily_frames.append(frame)
                elif record["rows"] != 0:
                    raise ValueError("Closed day has nonzero rows.")
            except Exception as exc:
                status = "invalid"
                error = str(exc)

        audit_rows.append({
            "date": day.isoformat(),
            "trading_day": trading_day,
            "status": status,
            "timing": record.get("timing", "") if record else "",
            "rows": record["rows"] if record else 0,
            "downloaded_at_utc": (
                record["downloaded_at_utc"] if record else ""
            ),
            "error": error,
        })

    audit = pd.DataFrame(audit_rows)
    save_csv(audit, REPORTS / "collection_audit.csv")
    print(audit.to_string(index=False))

    problems = audit.loc[
        ~audit["status"].isin(["complete", "market_closed", "pending"])
    ]

    if not problems.empty:
        raise SystemExit(
            "Resolve missing, failed or invalid collection dates first. "
            "The audit report has been saved."
        )

    history = pd.read_parquet(ROOT / "data/clean/history.parquet")
    history["session_date"] = pd.to_datetime(history["session_date"])

    bars = pd.concat(
        [history[COLUMNS], *daily_frames], ignore_index=True
    ).sort_values(["symbol", "session_date"])

    if bars.duplicated(["symbol", "session_date"]).any():
        raise ValueError("Duplicate keys after combining snapshots.")

    bars["intraday_return"] = bars["close"] / bars["open"] - 1

    grouped = bars.groupby("symbol")["intraday_return"]
    bars["intraday_volatility_20"] = grouped.transform(
        lambda values: values.rolling(20, min_periods=20).std()
    )
    bars["baseline_20"] = grouped.transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )

    path = ROOT / "data/clean/asof.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path, index=False)

    return bars


def create_forecast(bars, bundle, model_hash):
    name = bundle["selection"]["selected_model"]

    if name not in {"zero_return", "trailing_20_session_mean"}:
        raise SystemExit(
            "This daily stage expects the saved baseline selection. "
            "A learned model needs its complete daily feature pipeline."
        )

    latest_date = bars["session_date"].max()
    latest = bars.loc[
        bars["session_date"].eq(latest_date)
        & bars["symbol"].isin(ASSETS)
    ].copy()

    if len(latest) != 8 or latest["intraday_volatility_20"].isna().any():
        raise ValueError("Incomplete latest session or rolling history.")

    target = CALENDAR.next_session(latest_date.date().isoformat())
    target_open = CALENDAR.session_open(target)
    issued = pd.Timestamp(datetime.now(timezone.utc))

    latest["prediction"] = predict(latest, bundle)
    latest["score"] = (
        latest["prediction"]
        / latest["intraday_volatility_20"].clip(lower=0.0001)
    )

    latest["eligible"] = latest["prediction"] > 0.002
    latest["rank"] = np.nan
    latest["selected"] = False
    latest["weight"] = 0.0

    ordered = latest.loc[latest["eligible"]].sort_values(
        ["score", "symbol"], ascending=[False, True]
    ).index

    latest.loc[ordered, "rank"] = np.arange(1, len(ordered) + 1)
    latest.loc[ordered[:2], "selected"] = True
    latest.loc[ordered[:2], "weight"] = 0.5

    forecast_type = "advance" if issued < target_open else "late"
    forecast_id = issued.strftime("%Y%m%dT%H%M%S%fZ")

    latest["target_date"] = target.date().isoformat()
    latest["issued_at_utc"] = issued.isoformat()
    latest["forecast_type"] = forecast_type
    latest["forecast_id"] = forecast_id
    latest["model_sha256"] = model_hash
    latest["cost_per_side_bps"] = 10

    columns = [
        "symbol", "session_date", "target_date",
        "issued_at_utc", "forecast_type", "forecast_id",
        "model_sha256", "prediction",
        "intraday_volatility_20", "score",
        "eligible", "rank", "selected", "weight",
        "cost_per_side_bps",
    ]

    latest = latest[columns]
    save_csv(latest, ROOT / "data/signals/latest.csv")

    if forecast_type == "advance":
        save_csv(
            latest,
            ROOT / f"data/forecasts/{forecast_id}.csv",
        )
        print(f"\nSaved advance forecast for {target.date()}.")
    else:
        print(
            "\nLatest signals are late for their target opening. "
            "They were not saved as advance forecasts. "
            "Collect after 6 p.m. Central and run again."
        )

    print(latest[["symbol", "prediction", "eligible", "weight"]])


def score_forecasts(bars, model_hash):
    actual = bars.set_index(
        ["symbol", "session_date"]
    )["intraday_return"]

    seen_targets = set()
    scored = []

    for path in sorted((ROOT / "data/forecasts").glob("*.csv")):
        forecast = pd.read_csv(path)

        forecast["session_date"] = pd.to_datetime(
            forecast["session_date"]
        )
        forecast["target_date"] = pd.to_datetime(
            forecast["target_date"]
        )
        issued = pd.to_datetime(forecast["issued_at_utc"], utc=True)

        if (
            len(forecast) != 8
            or set(forecast["symbol"]) != ASSETS
            or forecast["symbol"].duplicated().any()
            or forecast["target_date"].nunique() != 1
            or issued.nunique() != 1
            or not forecast["model_sha256"].eq(model_hash).all()
            or not forecast["forecast_type"].eq("advance").all()
        ):
            raise ValueError(f"Invalid forecast snapshot: {path.name}")

        target = forecast["target_date"].iloc[0]
        source = forecast["session_date"].iloc[0]

        expected_target = CALENDAR.next_session(
            source.date().isoformat()
        )

        if (
            target.date() != expected_target.date()
            or issued.max() >= CALENDAR.session_open(
                target.date().isoformat()
            )
        ):
            raise ValueError(f"Invalid forecast timing: {path.name}")

        if target in seen_targets:
            continue

        keys = pd.MultiIndex.from_arrays([
            forecast["symbol"], forecast["target_date"]
        ])
        outcomes = actual.reindex(keys)

        if outcomes.isna().any():
            continue

        seen_targets.add(target)
        forecast["target_return"] = outcomes.to_numpy()
        scored.append(forecast)

    if not scored:
        print("\nNo completed advance-forecast sessions to score yet.")
        return

    results = pd.concat(scored, ignore_index=True)
    save_csv(results, REPORTS / "forward_scores.csv")

    metrics = calculate_metrics(
        "advance_forecasts",
        results["target_return"],
        results["prediction"],
    )
    metrics["target_sessions"] = int(
        results["target_date"].nunique()
    )
    save_csv(
        pd.DataFrame([metrics]),
        REPORTS / "forward_metrics.csv",
    )

    curves, summaries = [], []
    for cost in [0, 10, 25]:
        daily, summary = paper_backtest(
            results, results["prediction"], cost
        )
        curves.append(daily)
        summaries.append(summary)

    save_csv(
        pd.concat(curves, ignore_index=True),
        REPORTS / "forward_paper_daily.csv",
    )
    save_csv(
        pd.concat(summaries, ignore_index=True),
        REPORTS / "forward_paper_summary.csv",
    )

    print("\nAdvance-forecast results")
    print(pd.DataFrame([metrics]).to_string(index=False))


def main():
    REPORTS.mkdir(exist_ok=True)
    bundle, model_hash = load_selection()
    bars = prepare_data()
    create_forecast(bars, bundle, model_hash)
    score_forecasts(bars, model_hash)


if __name__ == "__main__":
    main()