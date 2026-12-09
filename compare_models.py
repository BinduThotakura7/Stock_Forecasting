import argparse
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from daily_review import CALENDAR, prepare_data
from evaluate_test import ASSETS, save_csv
from train_models import FEATURES, INPUT_COLUMNS, build_pipeline, calculate_metrics

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "models/comparison_models.joblib"
FORECASTS = ROOT / "data/model_comparison/forecasts"
REPORTS = ROOT / "reports"
FIRST_TARGET = pd.Timestamp("2026-12-04")
LAST_TARGET = pd.Timestamp("2026-12-11")


def utc_now():
    return pd.Timestamp.now(tz="UTC")


def setup_models():
    if BUNDLE.exists():
        print("Comparison models already saved. Keep this bundle frozen.")
        return

    data = pd.read_parquet(ROOT / "data/splits/history.parquet")
    data["target_date"] = pd.to_datetime(data["target_date"])
    data["session_date"] = pd.to_datetime(data["session_date"])

    training = data.loc[
        data["split"].isin(["train", "validation"])
    ].sort_values(["target_date", "symbol"]).copy()

    if training.empty or training["target_date"].max() >= pd.Timestamp("2026-01-01"):
        raise ValueError(
            "Comparison training must use the saved 2021-2025 development data."
        )

    if not (training["session_date"] < training["target_date"]).all():
        raise ValueError("Invalid training dates.")

    if not np.isfinite(
        training[FEATURES + ["target_return"]].to_numpy()
    ).all():
        raise ValueError("Invalid training features or labels.")

    print(
        f"Training {len(training)} rows through "
        f"{training['target_date'].max().date()}."
    )

    candidates = {
        f"ridge_alpha_{a:g}": Ridge(alpha=a)
        for a in (0.1, 1.0, 10.0)
    }

    for depth in (3, 6):
        for leaf in (20, 50):
            candidates[f"forest_depth_{depth}_leaf_{leaf}"] = (
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=42,
                    n_jobs=2,
                )
            )

    models = {
        "zero_return": None,
        "trailing_20_session_mean": None,
    }

    for name, estimator in candidates.items():
        print(f"Fitting {name}", flush=True)
        pipeline = build_pipeline(estimator)
        pipeline.fit(training[INPUT_COLUMNS], training["target_return"])
        models[name] = pipeline

    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    temporary = BUNDLE.with_suffix(".tmp")

    joblib.dump(
        {
            "models": models,
            "created_at_utc": utc_now().isoformat(),
            "training_rows": len(training),
            "last_training_target": (
                training["target_date"].max().date().isoformat()
            ),
            "feature_columns": INPUT_COLUMNS,
        },
        temporary,
    )

    temporary.replace(BUNDLE)
    print(f"Saved {len(models)} frozen comparison candidates to {BUNDLE}")


def make_features(bars):
    pieces = []

    for symbol, group in bars.groupby("symbol"):
        group = group.sort_values("session_date").copy()
        adjusted = group["adj_close"]

        for n in (1, 5, 20):
            group[f"return_{n}"] = adjusted.pct_change(
                n, fill_method=None
            )

        for n in (5, 20):
            group[f"price_vs_ma_{n}"] = (
                adjusted / adjusted.rolling(n).mean() - 1
            )

        intraday = group["close"] / group["open"] - 1

        group["volatility_20"] = (
            group["return_1"].rolling(20).std(ddof=1)
        )
        group["intraday_volatility_20"] = (
            intraday.rolling(20).std(ddof=1)
        )
        group["baseline_20"] = intraday.rolling(20).mean()
        group["range_ratio"] = (
            (group["high"] - group["low"]) / group["close"]
        )

        volume_mean = (
            group["volume"].rolling(20).mean().replace(0, np.nan)
        )
        group["volume_ratio_20"] = group["volume"] / volume_mean
        group["return_1_lag"] = group["return_1"].shift(1)
        pieces.append(group)

    all_features = pd.concat(pieces, ignore_index=True)

    market = all_features.loc[
        all_features["symbol"].eq("SPY"),
        ["session_date", "return_1", "return_1_lag"],
    ].rename(
        columns={
            "return_1": "spy_return",
            "return_1_lag": "spy_return_lag_1",
        }
    )

    sector = all_features.loc[
        all_features["symbol"].isin(["XLU", "XLV"]),
        ["symbol", "session_date", "return_1"],
    ].rename(
        columns={
            "symbol": "sector_etf",
            "return_1": "sector_return",
        }
    )

    features = all_features.loc[
        all_features["symbol"].isin(ASSETS)
    ].copy()

    features["sector_etf"] = np.where(
        features["symbol"].isin(["NEE", "DUK", "SO", "XLU"]),
        "XLU",
        "XLV",
    )

    features = features.merge(
        market, on="session_date", validate="many_to_one"
    )
    features = features.merge(
        sector,
        on=["session_date", "sector_etf"],
        validate="many_to_one",
    )

    latest = features.loc[
        features["session_date"].eq(bars["session_date"].max()),
        ["symbol", "session_date", *FEATURES, "baseline_20"],
    ].copy()

    if len(latest) != 8 or set(latest["symbol"]) != ASSETS:
        raise ValueError(
            "Expected eight forecast assets on the latest session."
        )

    if not np.isfinite(
        latest[FEATURES + ["baseline_20"]].to_numpy()
    ).all():
        raise ValueError("Latest features are incomplete or invalid.")

    return latest


def save_forecasts(bars, bundle, bundle_hash):
    features = make_features(bars)
    source = pd.Timestamp(features["session_date"].iloc[0])
    target = CALENDAR.next_session(source.date().isoformat())
    target_day = pd.Timestamp(target.date())

    if not FIRST_TARGET <= target_day <= LAST_TARGET:
        print(
            f"No new forecast: target {target.date()} "
            "is outside the study window."
        )
        return

    output = FORECASTS / f"{target.date()}.csv"

    if output.exists():
        print(
            f"Keeping the first saved comparison forecast "
            f"for {target.date()}."
        )
        return

    opening = CALENDAR.session_open(target)

    if utc_now() >= opening:
        print(
            f"Target {target.date()} has already opened. "
            "No advance forecast saved."
        )
        return

    if pd.Timestamp(bundle["last_training_target"]) >= source:
        raise ValueError(
            "Training outcomes overlap the forecast feature date."
        )

    blocks = []

    for name, pipeline in bundle["models"].items():
        block = features.copy()

        if name == "zero_return":
            predicted = np.zeros(len(block))
        elif name == "trailing_20_session_mean":
            predicted = block["baseline_20"].to_numpy()
        else:
            predicted = pipeline.predict(block[INPUT_COLUMNS])

        if not np.isfinite(predicted).all():
            raise ValueError(f"Invalid predictions from {name}.")

        block["model"] = name
        block["prediction"] = predicted
        blocks.append(block)

    forecast = pd.concat(blocks, ignore_index=True).rename(
        columns={"session_date": "feature_date"}
    )

    issued = utc_now()

    if issued >= opening:
        print(
            "Prediction calculation finished too late. "
            "No advance forecast saved."
        )
        return

    forecast["target_date"] = target.date().isoformat()
    forecast["issued_at_utc"] = issued.isoformat()
    forecast["bundle_sha256"] = bundle_hash

    FORECASTS.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8", newline="") as handle:
        forecast.to_csv(handle, index=False)

    print(
        f"Saved {len(forecast)} advance predictions "
        f"for {target.date()}."
    )


def score_forecasts(bars, bundle, bundle_hash):
    expected = {
        (model, symbol)
        for model in bundle["models"]
        for symbol in ASSETS
    }

    actual = bars[
        ["symbol", "session_date", "open", "close"]
    ].rename(
        columns={
            "session_date": "target_date",
            "open": "actual_open",
            "close": "actual_close",
        }
    )

    completed = []

    for path in sorted(FORECASTS.glob("*.csv")):
        frame = pd.read_csv(path)
        frame["target_date"] = pd.to_datetime(frame["target_date"])
        frame["feature_date"] = pd.to_datetime(frame["feature_date"])
        issued = pd.to_datetime(frame["issued_at_utc"], utc=True)
        pairs = set(zip(frame["model"], frame["symbol"]))

        if (
            len(frame) != len(expected)
            or pairs != expected
            or frame.duplicated(["model", "symbol"]).any()
            or frame["target_date"].nunique() != 1
            or frame["feature_date"].nunique() != 1
            or issued.nunique() != 1
            or not frame["bundle_sha256"].eq(bundle_hash).all()
            or not np.isfinite(frame["prediction"]).all()
        ):
            raise ValueError(
                f"Invalid comparison snapshot: {path.name}"
            )

        target = frame["target_date"].iloc[0]
        source = frame["feature_date"].iloc[0]
        expected_target = CALENDAR.next_session(
            source.date().isoformat()
        )

        if (
            target.date().isoformat() != path.stem
            or target.date() != expected_target.date()
            or not FIRST_TARGET <= target <= LAST_TARGET
            or issued.iloc[0] >= CALENDAR.session_open(expected_target)
            or issued.iloc[0] < pd.Timestamp(bundle["created_at_utc"])
            or pd.Timestamp(bundle["last_training_target"]) >= source
        ):
            raise ValueError(
                f"Invalid comparison timing: {path.name}"
            )

        frame = frame.merge(
            actual,
            on=["symbol", "target_date"],
            how="left",
            validate="many_to_one",
        )

        if frame[["actual_open", "actual_close"]].isna().any().any():
            print(f"Waiting for actual prices for {target.date()}.")
            continue

        frame["actual_return"] = (
            frame["actual_close"] / frame["actual_open"] - 1
        )
        frame["predicted_return_pct"] = frame["prediction"] * 100
        frame["actual_return_pct"] = frame["actual_return"] * 100
        frame["absolute_error_bps"] = (
            frame["prediction"] - frame["actual_return"]
        ).abs() * 10000

        completed.append(frame)

    if not completed:
        print("No completed model-comparison sessions to score yet.")
        return

    results = pd.concat(completed, ignore_index=True)
    overall, by_stock = [], []

    for model, group in results.groupby("model", sort=False):
        row = calculate_metrics(
            model, group["actual_return"], group["prediction"]
        )
        row["target_sessions"] = group["target_date"].nunique()
        overall.append(row)

    for (symbol, model), group in results.groupby(
        ["symbol", "model"], sort=False
    ):
        row = calculate_metrics(
            model, group["actual_return"], group["prediction"]
        )
        row.update(
            symbol=symbol,
            target_sessions=group["target_date"].nunique(),
        )
        by_stock.append(row)

    stock_scores = pd.DataFrame(by_stock)
    order = {
        name: i for i, name in enumerate(bundle["models"])
    }
    stock_scores["_order"] = stock_scores["model"].map(order)

    stock_scores = stock_scores.sort_values(
        ["symbol", "mae_bps", "_order"]
    )
    best = stock_scores.drop_duplicates("symbol").drop(
        columns="_order"
    )

    save_csv(
        results,
        REPORTS / "model_comparison_predictions_vs_actual.csv",
    )
    save_csv(
        pd.DataFrame(overall).sort_values("mae_bps"),
        REPORTS / "model_comparison_overall.csv",
    )
    save_csv(
        stock_scores.drop(columns="_order"),
        REPORTS / "model_comparison_by_stock.csv",
    )
    save_csv(
        best,
        REPORTS / "model_comparison_best_by_stock.csv",
    )

    print("\nLowest observed MAE by stock during this short study:")
    print(
        best[["symbol", "model", "rows", "mae_bps"]].to_string(
            index=False
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["setup", "daily"])
    args = parser.parse_args()

    if args.mode == "setup":
        setup_models()
        return

    if not BUNDLE.exists():
        raise SystemExit(
            "Run python compare_models.py setup first."
        )

    payload = BUNDLE.read_bytes()
    bundle = joblib.load(io.BytesIO(payload))

    if (
        bundle["feature_columns"] != INPUT_COLUMNS
        or len(bundle["models"]) != 9
    ):
        raise ValueError("Unexpected comparison model bundle.")

    bundle_hash = hashlib.sha256(payload).hexdigest()

    bars = prepare_data()
    score_forecasts(bars, bundle, bundle_hash)
    save_forecasts(bars, bundle, bundle_hash)


if __name__ == "__main__":
    main()