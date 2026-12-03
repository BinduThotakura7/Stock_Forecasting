import argparse
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import pyspark
from pyspark.sql import SparkSession, Window, functions as F


ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, choices=[1, 2], required=True)
parser.add_argument(
    "--rows", type=int, choices=[100000, 1000000], required=True
)
args = parser.parse_args()

os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

spark = (
    SparkSession.builder
    .master(f"local[{args.workers}]")
    .appName("Stock Forecasting Spark Benchmark")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.adaptive.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    source = spark.read.parquet(
        str(ROOT / "data/clean/history.parquet")
    ).select("symbol", "session_date", "adj_close")

    source_rows = source.count()
    replicas = math.ceil(args.rows / source_rows)

    replay = (
        source.crossJoin(
            spark.range(replicas).withColumnRenamed("id", "replica")
        )
        .repartition(8, "symbol", "replica")
        .cache()
    )

    actual_rows = replay.count()

    ordered = Window.partitionBy(
        "symbol", "replica"
    ).orderBy("session_date")

    rolling = ordered.rowsBetween(-19, 0)

    features = (
        replay
        .withColumn(
            "return_1",
            F.col("adj_close")
            / F.lag("adj_close").over(ordered) - 1,
        )
        .withColumn("ma20", F.avg("adj_close").over(rolling))
        .withColumn(
            "vol20", F.stddev_samp("return_1").over(rolling)
        )
    )

    def materialize():
        return features.agg(
            F.sum("ma20").alias("ma_checksum"),
            F.sum("vol20").alias("vol_checksum"),
        ).first()

    print(f"Requested rows: {args.rows}")
    print(f"Actual replay rows: {actual_rows}")
    print("Running one warm-up...", flush=True)
    materialize()

    results = []
    for repetition in range(1, 4):
        started = perf_counter()
        checksums = materialize()
        seconds = perf_counter() - started

        results.append({
            "workers": args.workers,
            "requested_rows": args.rows,
            "actual_rows": actual_rows,
            "replicas": replicas,
            "repetition": repetition,
            "seconds": seconds,
            "ma_checksum": checksums["ma_checksum"],
            "vol_checksum": checksums["vol_checksum"],
        })
        print(
            f"Run {repetition}: {seconds:.3f} seconds",
            flush=True,
        )

    output = (
        ROOT / "data/benchmark"
        / f"w{args.workers}_r{args.rows}"
    )

    started = perf_counter()
    features.select(
        "symbol", "replica", "session_date", "ma20", "vol20"
    ).write.mode("overwrite").parquet(str(output))
    write_seconds = perf_counter() - started

    output_bytes = sum(
        file.stat().st_size for file in output.rglob("*.parquet")
    )

    for row in results:
        row["output_bytes"] = output_bytes
        row["write_seconds"] = write_seconds

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    stem = f"spark_benchmark_w{args.workers}_r{args.rows}"
    pd.DataFrame(results).to_csv(
        reports / f"{stem}.csv", index=False
    )

    (reports / f"{stem}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version,
        "spark": pyspark.__version__,
        "workers": args.workers,
        "shuffle_partitions": 8,
        "source_rows": source_rows,
        "requested_rows": args.rows,
        "actual_rows": actual_rows,
        "warmups": 1,
        "measured_repetitions": 3,
        "timing_scope": "rolling transformations over cached replay input",
        "workload": "historical replicas for engineering measurement only",
    }, indent=2) + "\n")

    replay.unpersist()
    print("Saved benchmark results.")

finally:
    spark.stop()