import argparse
import hashlib
import io

import joblib
import numpy as np
import pandas as pd

from compare_models import (
    ROOT,
    BUNDLE,
    FIRST_TARGET,
    LAST_TARGET,
    make_features,
    utc_now,
)
from daily_review import CALENDAR, prepare_data
from evaluate_test import ASSETS, save_csv
from train_models import INPUT_COLUMNS, calculate_metrics


def run(through):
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

    last = min(
        pd.Timestamp(through),
        LAST_TARGET,
        bars["session_date"].max(),
    )

    if last < FIRST_TARGET:
        print("No completed study dates are available yet.")
        return

    blocks = []

    for session in CALENDAR.sessions_in_range(FIRST_TARGET, last):
        target = pd.Timestamp(session.date())
        previous = CALENDAR.previous_session(session)
        feature_day = pd.Timestamp(previous.date())

        features = make_features(
            bars.loc[bars["session_date"].le(feature_day)]
        )

        if not features["session_date"].eq(feature_day).all():
            raise ValueError(
                f"Missing feature session {feature_day.date()}."
            )

        if pd.Timestamp(bundle["last_training_target"]) >= feature_day:
            raise ValueError(
                "Training outcomes overlap the simulation feature date."
            )

        observed = bars.loc[
            bars["session_date"].eq(target)
            & bars["symbol"].isin(ASSETS)
        ].set_index("symbol")

        if len(observed) != 8 or set(observed.index) != ASSETS:
            raise ValueError(
                f"Incomplete outcomes for {target.date()}."
            )

        for model, pipeline in bundle["models"].items():
            frame = features[["symbol"]].copy()

            if model == "zero_return":
                prediction = np.zeros(len(features))
            elif model == "trailing_20_session_mean":
                prediction = features["baseline_20"].to_numpy()
            else:
                prediction = pipeline.predict(
                    features[INPUT_COLUMNS]
                )

            if not np.isfinite(prediction).all():
                raise ValueError(
                    f"Invalid predictions from {model}."
                )

            aligned = observed.reindex(frame["symbol"])

            frame["model"] = model
            frame["feature_date"] = feature_day
            frame["target_date"] = target
            frame["prediction"] = prediction
            frame["actual_open"] = aligned["open"].to_numpy()
            frame["actual_close"] = aligned["close"].to_numpy()

            frame["actual_return"] = (
                frame["actual_close"] / frame["actual_open"] - 1
            )
            frame["predicted_return_pct"] = (
                frame["prediction"] * 100
            )
            frame["actual_return_pct"] = (
                frame["actual_return"] * 100
            )
            frame["absolute_error_bps"] = (
                frame["prediction"] - frame["actual_return"]
            ).abs() * 10000

            frame["evaluation_type"] = "retrospective"
            frame["bundle_sha256"] = bundle_hash
            blocks.append(frame)

    results = pd.concat(blocks, ignore_index=True)
    results["generated_at_utc"] = utc_now().isoformat()

    overall, by_stock = [], []

    for model, group in results.groupby("model", sort=False):
        row = calculate_metrics(
            model,
            group["actual_return"],
            group["prediction"],
        )
        row["target_sessions"] = group["target_date"].nunique()
        overall.append(row)

    for (symbol, model), group in results.groupby(
        ["symbol", "model"], sort=False
    ):
        row = calculate_metrics(
            model,
            group["actual_return"],
            group["prediction"],
        )
        row.update(
            symbol=symbol,
            target_sessions=group["target_date"].nunique(),
        )
        by_stock.append(row)

    scores = pd.DataFrame(by_stock)
    order = {
        model: i for i, model in enumerate(bundle["models"])
    }
    scores["_order"] = scores["model"].map(order)
    scores = scores.sort_values(
        ["symbol", "mae_bps", "_order"]
    )

    best = scores.drop_duplicates("symbol").drop(
        columns="_order"
    )

    folder = ROOT / "reports"

    save_csv(
        results,
        folder / "retrospective_comparison_predictions_vs_actual.csv",
    )
    save_csv(
        pd.DataFrame(overall).sort_values("mae_bps"),
        folder / "retrospective_comparison_overall.csv",
    )
    save_csv(
        scores.drop(columns="_order"),
        folder / "retrospective_comparison_by_stock.csv",
    )
    save_csv(
        best,
        folder / "retrospective_comparison_best_by_stock.csv",
    )

    print(
        "Saved retrospective comparisons for "
        f"{results['target_date'].nunique()} sessions."
    )
    print(
        "These predictions were generated after the outcomes, "
        "not recorded in advance."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", default="2026-12-11")
    run(parser.parse_args().through)