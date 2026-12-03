import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_models import calculate_metrics


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

ASSETS = {"NEE", "DUK", "SO", "JNJ", "MRK", "ABBV", "XLU", "XLV"}


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def digest(path):
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No input files found: {path}")

    result = hashlib.sha256()
    for file in files:
        result.update(file.name.encode())
        result.update(file.read_bytes())
    return result.hexdigest()


def load_selection():
    model_path = ROOT / "models/selected_model.joblib"
    bundle = joblib.load(model_path)
    selection = json.loads((REPORTS / "selection.json").read_text())

    if bundle["selection"] != selection:
        raise ValueError("The saved model and selection.json disagree.")

    return bundle, digest(model_path)


def predict(frame, bundle):
    name = bundle["selection"]["selected_model"]

    if name == "zero_return":
        return np.zeros(len(frame))

    if name == "trailing_20_session_mean":
        return frame["baseline_20"].to_numpy()

    columns = bundle["selection"]["feature_columns"]
    return bundle["pipeline"].predict(frame[columns])


def paper_backtest(frame, predictions, cost_bps):
    data = frame.copy()
    data["prediction"] = np.asarray(predictions)
    round_trip_cost = 2 * cost_bps / 10_000
    rows = []

    for target_date, block in data.groupby("target_date", sort=True):
        if len(block) != 8 or set(block["symbol"]) != ASSETS:
            raise ValueError(f"Incomplete asset set for {target_date}")

        eligible = block.loc[
            block["prediction"] > round_trip_cost
        ].copy()

        eligible["score"] = (
            eligible["prediction"]
            / eligible["intraday_volatility_20"].clip(lower=0.0001)
        )

        chosen = eligible.sort_values(
            ["score", "symbol"], ascending=[False, True]
        ).head(2)

        selected_return = float(
            0.5 * (chosen["target_return"] - round_trip_cost).sum()
        )

        sector_returns = block.set_index("symbol").loc[
            ["XLU", "XLV"], "target_return"
        ]

        rows.append({
            "target_date": target_date,
            "cost_per_side_bps": cost_bps,
            "positions": len(chosen),
            "selected_return": selected_return,
            "sector_return": float(
                sector_returns.mean() - round_trip_cost
            ),
            "equal_weight_return": float(
                block["target_return"].mean() - round_trip_cost
            ),
        })

    daily = pd.DataFrame(rows)
    summaries = []

    for strategy in ["selected", "sector", "equal_weight"]:
        equity = (1 + daily[f"{strategy}_return"]).cumprod()
        peak = equity.cummax().clip(lower=1.0)
        drawdown = equity / peak - 1

        daily[f"{strategy}_equity"] = equity
        daily[f"{strategy}_drawdown"] = drawdown

        exposure = (
            daily["positions"] * 0.5
            if strategy == "selected"
            else pd.Series(1.0, index=daily.index)
        )

        summaries.append({
            "cost_per_side_bps": cost_bps,
            "strategy": strategy,
            "sessions": len(daily),
            "total_return_pct": float((equity.iloc[-1] - 1) * 100),
            "max_drawdown_pct": float(drawdown.min() * 100),
            "active_sessions": int((exposure > 0).sum()),
            "average_gross_exposure": float(exposure.mean()),
            "average_daily_turnover": float(2 * exposure.mean()),
        })

    return daily, pd.DataFrame(summaries)


def main():
    REPORTS.mkdir(exist_ok=True)

    bundle, model_hash = load_selection()
    source = ROOT / "data/splits/history.parquet"

    signature = {
        "model_sha256": model_hash,
        "split_data_sha256": digest(source),
    }

    marker = REPORTS / "test_run.json"

    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous["signature"] != signature:
            raise SystemExit(
                "Inputs changed after the saved test. "
                "Keep the original selection and test results for review."
            )
        print("Historical test already saved with the same inputs.")
        print(pd.read_csv(REPORTS / "historical_test.csv").to_string(index=False))
        return

    data = pd.read_parquet(source)

    for column in ["session_date", "target_date"]:
        data[column] = pd.to_datetime(data[column])

    development = data.loc[data["split"].isin(["train", "validation"])]
    test = (
        data.loc[data["split"] == "test"]
        .sort_values(["target_date", "symbol"])
        .copy()
    )

    if test.empty or test.duplicated(["symbol", "target_date"]).any():
        raise ValueError("The test partition is empty or contains duplicates.")

    if development["target_date"].max() >= test["session_date"].min():
        raise ValueError("Development outcomes overlap test feature dates.")

    if not test["target_date"].between(
        "2026-01-01", "2026-10-30"
    ).all():
        raise ValueError("Unexpected test dates.")

    name = bundle["selection"]["selected_model"]

    forecasts = {
        "zero_return": np.zeros(len(test)),
        "trailing_20_session_mean": test["baseline_20"].to_numpy(),
    }
    forecasts[name] = predict(test, bundle)

    metrics = []
    for model_name, predictions in forecasts.items():
        row = calculate_metrics(
            model_name, test["target_return"], predictions
        )
        row["selected"] = model_name == name
        row["target_sessions"] = int(test["target_date"].nunique())
        metrics.append(row)

    report = pd.DataFrame(metrics)
    save_csv(report, REPORTS / "historical_test.csv")

    test["selected_prediction"] = forecasts[name]
    save_csv(test, ROOT / "data/predictions/historical_test.csv")

    by_symbol = []
    for symbol, block in test.groupby("symbol"):
        row = calculate_metrics(
            name, block["target_return"], block["selected_prediction"]
        )
        row["symbol"] = symbol
        by_symbol.append(row)

    save_csv(
        pd.DataFrame(by_symbol),
        REPORTS / "historical_test_by_symbol.csv",
    )

    curves, summaries = [], []
    for cost in [0, 10, 25]:
        daily, summary = paper_backtest(
            test, test["selected_prediction"], cost
        )
        curves.append(daily)
        summaries.append(summary)

    save_csv(
        pd.concat(curves, ignore_index=True),
        REPORTS / "paper_daily.csv",
    )
    save_csv(
        pd.concat(summaries, ignore_index=True),
        REPORTS / "paper_summary.csv",
    )

    marker.write_text(json.dumps({
        "signature": signature,
        "selected_model": name,
        "test_rows": len(test),
        "test_sessions": int(test["target_date"].nunique()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "costs_per_side_bps": [0, 10, 25],
        "cash_yield": 0,
    }, indent=2) + "\n")

    print(report.to_string(index=False))
    print("\nSaved historical test and paper simulation reports.")


if __name__ == "__main__":
    main()