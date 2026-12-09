# Stock Forecasting

This is my Big Data Project

The project studies U.S. utilities and healthcare stocks and ETFs. I use PySpark to clean historical prices and create forecasting features, then compare simple baselines with Ridge regression and random forest models.

The goal is to predict the next trading session’s open-to-close return:

`Next session return = Close / Open - 1`

The project collects data for NEE, DUK, SO, JNJ, MRK, ABBV, XLU, XLV and SPY. SPY provides market context; the other eight symbols are the forecast assets.

## What you need

- Python 3.11
- Java JDK 17
- Git
- Internet access for installing packages and downloading prices

The project was developed and run on macOS using PySpark 4.0.1. Windows setup instructions are included below, but Windows execution has not yet been tested for this project.

## Download the project

Open a terminal and run:

```bash
git clone https://github.com/BinduThotakura7/Stock_Forecasting.git
cd Stock_Forecasting
```

If you already have the project, open its existing folder instead.

Run all project commands from the folder containing `collect.py` and `requirements.txt`. You can use the Terminal tab in IntelliJ.

## Set up the local environment

Choose the instructions for your operating system.

### macOS

Create a Python environment outside the project folder:

```bash
python3.11 -m venv "$HOME/.venvs/stock_forecasting"
source "$HOME/.venvs/stock_forecasting/bin/activate"
```

Install the packages:

```bash
python -m pip install -r requirements.txt
python -m pip install "streamlit==1.68.0"
python -m pip check
```

Configure Java and Spark:

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 17)
export PATH="$JAVA_HOME/bin:$PATH"

export PYSPARK_PYTHON="$VIRTUAL_ENV/bin/python"
export SPARK_LOCAL_IP=127.0.0.1

export PYSPARK_SUBMIT_ARGS="--conf spark.driver.host=127.0.0.1 --conf spark.driver.bindAddress=127.0.0.1 pyspark-shell"
```

Check the versions:

```bash
python --version
java -version
python -c "import pyspark; print(pyspark.__version__)"
```

You should see Python 3.11, Java 17 and PySpark 4.0.1.

### Windows

These commands use **Command Prompt**, not PowerShell. Install Python 3.11 and JDK 17 before starting.

Create and activate the environment:

```bat
py -3.11 -m venv "%USERPROFILE%\.venvs\stock_forecasting"
call "%USERPROFILE%\.venvs\stock_forecasting\Scripts\activate.bat"
```

Install the packages:

```bat
python -m pip install -r requirements.txt
python -m pip install "streamlit==1.68.0"
python -m pip check
```

Set `JAVA_HOME` to your actual JDK 17 installation folder. Replace the example path below before running it:

```bat
set "JAVA_HOME=C:\path\to\your\jdk-17"
set "PATH=%JAVA_HOME%\bin;%PATH%"

set "PYSPARK_PYTHON=%VIRTUAL_ENV%\Scripts\python.exe"
set "SPARK_LOCAL_IP=127.0.0.1"

set "PYSPARK_SUBMIT_ARGS=--conf spark.driver.host=127.0.0.1 --conf spark.driver.bindAddress=127.0.0.1 pyspark-shell"
```

Check the versions:

```bat
python --version
java -version
python -c "import pyspark; print(pyspark.__version__)"
```

If Spark encounters Windows-specific Hadoop or winutils errors, use Ubuntu through [Windows Subsystem for Linux](https://learn.microsoft.com/en-us/windows/wsl/install) and create a separate Linux environment.

### When opening a new terminal

Activate the existing environment again and repeat the Java and Spark settings for your operating system.

You do not need to recreate the environment or reinstall the packages every day.

## Run the historical pipeline

Run the following steps in order. Wait for each command to finish successfully before continuing.

The `data` and `models` folders are excluded from GitHub, so a fresh clone needs to generate them.

Keep a separate copy of any downloaded reference reports before starting a new reproduction. Use a separate checkout if you want to preserve an existing experiment.

## Project Flowchart

```mermaid
flowchart TD
    A["Historical data and prepared features"] --> B["Fit and freeze nine candidates"]

    C["Collect daily prices after 6 pm Central"] --> D{"Quality checks pass?"}

    D -- No --> E["Resolve missing or invalid dates"]
    E --> C

    D -- Yes --> F["Build the same 12 features"]

    B --> G["Forecast eight assets with each candidate"]
    F --> G

    G --> H{"Before target opening and within study?"}

    H -- No --> I["Save no new advance forecast"]
    H -- Yes --> J["Preserve first forecast and actual issue time"]

    J --> K["Collect and validate actual target prices"]
    K --> L["Match forecasts and actuals by stock and date"]
    L --> M["Calculate errors for every stock and model"]
    M --> N["Update charts, report, and presentation"]
```

### 1. Download historical prices

```bash
python -u collect.py history
```

The configured historical period is January 1, 2021 through November 11, 2026.

A successful run prints:

- `"status": "complete"`
- An empty `"errors"` object
- The number of downloaded rows
- A `Saved to ...` folder path

Keep that folder path for the next step.

### 2. Update the input path in clean.py

Open `clean.py` and find the `SOURCE` assignment.

Replace its original timestamped path with the `bars.csv` path from your own download:

```python
SOURCE = Path("data/raw/history/YOUR_TIMESTAMP/bars.csv")
```

Replace `YOUR_TIMESTAMP` with the actual folder name. Use forward slashes, including on Windows.

### 3. Clean and validate the data

```bash
python -u clean.py
```

This checks for missing dates, unexpected dates, duplicate records, and invalid prices or volume.

All four checks should be zero before continuing.

The clean data is saved to:

```text
data/clean/history.parquet
```

A Parquet output may be a directory containing several part files.

### 4. Build the forecasting features

```bash
python -u build_features.py
```

This creates features from information available by the current session’s close and labels them with the following trading session’s return.

Output:

```text
data/features/history.parquet
```

### 5. Create the time splits and baseline results

```bash
python -u split_and_baselines.py
```

The project uses chronological partitions:

- Training targets from 2021 through 2024
- Validation targets from 2025
- Historical test targets from January through October 2026

Outputs include:

```text
data/splits/history.parquet
reports/baseline_validation.csv
```

### 6. Validate and select the model

```bash
python -u train_models.py
```

The script compares two baselines, three Ridge settings and four random forest settings using monthly expanding validation during 2025.

Outputs include:

```text
reports/model_validation.csv
reports/selection.json
models/selected_model.joblib
data/predictions/validation.csv
```

The original run selected the `zero_return` baseline because it had the lowest validation MAE. The project keeps this result even when a more complex model does not improve performance.

### 7. Evaluate the historical test

When `evaluate_test.py` is available, run:

```bash
python -u evaluate_test.py
```

This saves the historical test results and paper simulation:

```text
reports/historical_test.csv
reports/historical_test_by_symbol.csv
reports/paper_daily.csv
reports/paper_summary.csv
reports/test_run.json
```

After testing, keep the selected model and test inputs frozen. The script checks their hashes and stops if they change.

Do not delete the test marker or retrain models to improve the saved test score.

## Collect daily data

The configured collection window is **November 12 through December 11, 2026**, covering 30 calendar days.

After **6:00 p.m. Central**, run:

```bash
python -u collect.py daily
```

Then run the daily review:

```bash
python -u daily_review.py
```

The collector uses America/Chicago time, even if the computer uses another timezone.

Expected results are:

| Date type | Status | Price rows |
|---|---|---:|
| Trading day | `complete` | 9 |
| Weekend or exchange holiday | `market_closed` | 0 |

Keep the closed-day manifests because the collection audit checks those dates too.

The collector rejects future dates and dates outside the configured window.

### Recover a missed date

Use `--date` to collect a missing completed date:

```bash
python -u collect.py daily --date 2026-11-23
```

Replace the example date with the date listed in your audit.

A later download is recorded as `backfill`. It supplies missing prices but does not prove that a forecast was issued in advance.

After resolving missing dates, rerun:

```bash
python -u daily_review.py
```

The audit is saved to:

```text
reports/collection_audit.csv
```

### How advance forecasts work

After a successful audit, the review creates the latest signals and saves a forecast only when its actual issue time is before the target trading session opens.

Once the target session finishes and its prices are collected, the review can evaluate that forecast.

Outputs include:

```text
data/signals/latest.csv
data/forecasts/
reports/forward_metrics.csv
reports/forward_paper_daily.csv
reports/forward_paper_summary.csv
```

Signals marked `late` are excluded from advance-forecast evaluation.

The current daily stage supports the two baseline selections. A selected Ridge or random forest model needs its complete daily feature pipeline before it can be used in this stage.

## View the results

Start the dashboard:

```bash
python -m streamlit run app.py
```

Open this address in a browser:

```text
http://localhost:8501
```

The dashboard displays:

- Validation results and the selected model
- Historical test results
- Historical paper simulation
- Daily collection audit
- Latest signals
- Completed advance-forecast results
- Spark benchmark results

The dashboard reads saved files. It does not collect prices or train models automatically.

After running a script in another configured terminal, click **Refresh saved results**.

Empty advance-forecast panels are expected until a valid forecast has completed target outcomes.

Stop the dashboard with **Ctrl+C**.

You can also open the CSV files directly from the `reports` folder.

## Run the Spark benchmark

Run these commands separately:

```bash
python -u benchmark_spark.py --workers 1 --rows 100000
python -u benchmark_spark.py --workers 2 --rows 100000
python -u benchmark_spark.py --workers 1 --rows 1000000
python -u benchmark_spark.py --workers 2 --rows 1000000
```

Each case performs one warmup and three measured calculations. CSV results and environment metadata are saved under `reports`.

The benchmark repeats historical records to measure processing performance. These replay records are excluded from model training and financial evaluation.

## Notes

- Run the historical preparation and model selection when setting up the experiment. They are not daily tasks.
- During the collection window, the daily routine is `collect.py daily` followed by `daily_review.py`.
- Keep raw data, model files, virtual environments and secrets out of Git.
- The complete workflow requires all nine project scripts. If a script is missing from the cloned repository, that step cannot run until the file is published.
