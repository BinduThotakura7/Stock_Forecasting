# Stock Forecasting

A Big Data Project.

The project studies U.S. utilities and healthcare stocks and ETFs. I use PySpark to clean historical prices and create forecasting features, then compare simple baselines with Ridge regression and random forest models.

The goal is to predict the next trading session’s open-to-close return:

`Next session return = Close / Open - 1`

The project collects data for NEE, DUK, SO, JNJ, MRK, ABBV, XLU, XLV and SPY. SPY provides market context; the other eight symbols are the forecast assets.

## System architecture

Historical prices go through Spark preparation before model fitting. Daily snapshots go through a quality audit and the same feature calculations. Streamlit reads saved reports.

```mermaid
flowchart TD
    Y["Yahoo Finance via yfinance"] --> C["collect.py"]
    C --> R["Timestamped price CSVs and JSON manifests"]

    subgraph Historical["Historical preparation"]
        S["clean.py: validate historical prices with PySpark"]
        F["build_features.py: create 12 numeric features"]
        T["split_and_baselines.py: chronological partitions"]
        S --> F --> T
    end

    R --> S
    T --> H["train_models.py: historical model selection"]
    H --> HT["evaluate_test.py: historical test and paper simulation"]
    T --> M["compare_models.py setup: fit and freeze nine candidates"]

    R --> A["daily_review.prepare_data: audit daily snapshots"]
    S --> A
    A --> L["Build the same live features"]
    L --> P["compare_models.py daily: candidate predictions"]
    M --> P
    P --> V["Preserve eligible advance forecasts before target opening"]
    V --> E["Match completed forecasts with actual target prices"]
    A --> E
    E --> Q["Recorded advance comparison reports"]

    A --> B["retrospective_compare.py: historical simulation"]
    M --> B
    B --> U["Separate retrospective comparison reports"]

    S --> K["benchmark_spark.py: separate replay benchmark"]
    K --> N["Processing benchmark reports"]

    HT --> D["app.py: Streamlit dashboard"]
    Q --> D
    U --> D
    N --> D
```

The eight forecast assets use SPY as market context. The models use 12 numeric predictors plus the asset symbol. The nine candidates are two baselines, three Ridge settings and four random forest settings.

Advance forecasts include their actual issue time and model hash. Retrospective calculations use separate reports and keep that label. Backfilled prices recover actual outcomes without recreating an earlier forecast issue time.

### Architecture roles

I use the roles in [NIST SP 1500-6r2](https://doi.org/10.6028/NIST.SP.1500-6r2) to describe this local implementation:

| Role | Project component |
|---|---|
| Data provider | Yahoo Finance accessed through yfinance |
| Application provider | Collection, preparation, forecasting and evaluation scripts |
| Framework provider | Local Spark and Parquet/CSV storage |
| Data consumer | User viewing the dashboard and reports |
| System orchestrator | Manual terminal commands, configuration and collection checks |

This mapping is my project interpretation of the NIST roles.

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

Install the packages. Streamlit is installed separately because the current requirements file does not include it:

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

Install the packages. Streamlit is installed separately because the current requirements file does not include it:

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

### Viewing results, restoring data, or starting a new experiment

- **View the saved results:** after environment setup, go directly to the dashboard section. This displays the reports included in the repository.
- **Restore the December comparison:** rebuild historical preparation through Step 5, then run comparison setup and recover daily snapshots. Skip historical model selection and historical testing for this path.
- **Run a full new experiment:** use a separate clone and follow all historical steps.

In a fresh clone, preserve the supplied reports before generating a new historical selection and test:

```bash
python -c "from pathlib import Path; Path('reports').rename('reference_reports')"
python -c "from pathlib import Path; Path('reports').mkdir(exist_ok=True)"
```

Run these two commands once in the fresh clone. The archived folder retains the original test marker and reports.

If you are restoring the original experiment, restore its matching data and model files from backup. If you are only rebuilding the December comparison, leave the original historical reports in place and skip Steps 6 and 7.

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

After a successful historical download, replace the SOURCE assignment with this line:

```python
SOURCE = sorted(Path("data/raw/history").glob("*/bars.csv"))[-1]
```

This selects the latest timestamped historical download. Keep that source fixed once you start the experiment.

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

After historical model selection, run:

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

## Set up the nine-candidate comparison

Once data/splits/history.parquet exists, run:

```bash
python -u compare_models.py setup
```

This fits the comparison candidates on the saved 2021-2025 development data and creates:

```text
models/comparison_models.joblib
```

Setup keeps an existing bundle unchanged. It is a one-time step, not a daily training task.

If recorded advance forecasts already exist, restore their original matching model bundle. A newly fitted bundle has a different hash and cannot replace the bundle associated with those records.

## Collect daily data

The configured collection window is **November 12 through December 11, 2026**, covering 30 calendar days.

This window has ended. To recover prices now, use explicit dates. Running collect.py daily without a date after December 11 is rejected.

During the configured window, after **6:00 p.m. Central**, run:

```bash
python -u collect.py daily
python -u compare_models.py daily
```

The collector uses America/Chicago time. The comparison command audits the data, scores completed recorded forecasts and saves the next eligible forecast before its target session opens.

| Date type | Expected status | Price rows |
|---|---|---:|
| Trading day | complete | 9 |
| Weekend or exchange holiday | market_closed | 0 |

Keep the closed-day manifests because the audit checks those dates too.

### Recover a missed date

Use --date with a completed date inside the collection window:

```bash
python -u collect.py daily --date 2026-12-11
```

A later download is recorded as backfill. It recovers prices without proving that a forecast was issued in advance.

### Recover the whole window in a fresh clone

A fresh clone needs daily snapshots for all elapsed collection dates, including closed dates.

Create an optional file named backfill_daily.py in the project root:

```python
from datetime import date, timedelta
import subprocess
import sys

day = date(2026, 11, 12)
last_day = date(2026, 12, 11)

while day <= last_day:
    subprocess.run(
        [
            sys.executable,
            "-u",
            "collect.py",
            "daily",
            "--date",
            day.isoformat(),
        ],
        check=True,
    )
    day += timedelta(days=1)
```

Run it with:

```bash
python -u backfill_daily.py
```

This downloads the whole window and stops on a failed collection. Existing dates receive another timestamped snapshot. If collection is already complete, skip this batch and recover only dates that need attention.

## Compare forecasts with actual returns

### Recorded advance forecasts

After collecting the required dates, run:

```bash
python -u compare_models.py daily
```

The script writes the collection audit, validates local snapshots and matches saved forecasts with actual prices by asset and target date.

It preserves the first saved candidate forecast for a target date. A forecast target after December 11 is outside this study, so a message saying no new forecast was saved is expected.

When completed eligible forecasts exist, outputs include:

```text
reports/model_comparison_predictions_vs_actual.csv
reports/model_comparison_overall.csv
reports/model_comparison_by_stock.csv
reports/model_comparison_best_by_stock.csv
```

### Retrospective comparison

Run:

```bash
python -u retrospective_compare.py --through 2026-12-11
```

This uses features from the preceding session and compares each candidate with actual target returns. It explicitly labels the results retrospective.

Outputs:

```text
reports/retrospective_comparison_predictions_vs_actual.csv
reports/retrospective_comparison_overall.csv
reports/retrospective_comparison_by_stock.csv
reports/retrospective_comparison_best_by_stock.csv
```

A complete December 4-11 retrospective comparison covers six trading sessions: December 4, 7, 8, 9, 10 and 11.

With eight assets and nine candidates, expect **432 candidate predictions**, or **48 outcomes per candidate**. Check the generated reports to confirm the dates actually evaluated.

Retrospective calculations do not establish forecasts recorded before the outcomes. Missing advance forecasts cannot be recovered by backdating predictions.

The collection audit is saved to:

```text
reports/collection_audit.csv
```

Resolve missing, failed or invalid dates before continuing.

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
- Forecast-versus-actual comparisons by stock and model

The dashboard reads saved files. It does not collect prices or train models automatically.

After running a script in another configured terminal, click **Refresh saved results**.

Empty advance-forecast panels are expected until a valid forecast has completed target outcomes.

### Show the stock comparison

1. Scroll to **Forecast versus actual by stock**.
2. Select **Retrospective comparison** or **Recorded advance forecasts**.
3. Review the overall model errors and lowest observed MAE for each stock.
4. Choose a stock and compare its predicted and actual returns.
5. Use the model selector to change the chart.

| Measure | Meaning |
|---|---|
| MAE | Average absolute return error; lower is better |
| RMSE | Error measure that gives larger errors more weight |
| Basis points | 100 basis points equal one percentage point of return |
| Direction accuracy | Percentage of predictions with the correct return sign |
| Lowest observed MAE | Best score for the displayed sample, rather than a guaranteed future winner |

Direction accuracy is blank for the zero-return baseline because it does not predict an up-or-down direction.

The transaction-cost selector affects paper-simulation panels. It does not change forecast-error tables.

The original selected-model signals and forward-paper panels use a separate workflow in daily_review.py. Those panels can remain empty while the nine-candidate retrospective comparison has results.

Stop the dashboard with **Ctrl+C**.

You can also open the CSV files directly from the `reports` folder.

## Where files are stored

| Folder | Contents |
|---|---|
| data/raw/history/ | Timestamped historical downloads |
| data/raw/daily/ | Daily price CSVs and manifests |
| data/clean/ | Validated historical and combined data |
| data/features/ | Historical forecasting features |
| data/splits/ | Chronological model partitions |
| data/model_comparison/forecasts/ | First recorded candidate forecast for each target date |
| models/ | Saved selected-model and comparison bundles |
| reports/ | Collection audits, model errors, paper results and benchmarks |

Keep separate backups of data/ and models/. They are excluded from GitHub and are not recreated just by cloning the repository.

## Run the Spark benchmark

Run these commands separately:

```bash
python -u benchmark_spark.py --workers 1 --rows 100000
python -u benchmark_spark.py --workers 2 --rows 100000
python -u benchmark_spark.py --workers 1 --rows 1000000
python -u benchmark_spark.py --workers 2 --rows 1000000
```

The worker setting controls local Spark worker threads on one computer. Each case performs one warmup and three measured calculations. CSV results and environment metadata are saved under `reports`.

The benchmark repeats historical records to measure processing performance. These replay records are excluded from model training and financial evaluation.

## Troubleshooting

| Message or problem | What to check |
|---|---|
| python: command not found | Activate the virtual environment in the current terminal. |
| No module named streamlit | Install Streamlit in the active environment using the setup command above. |
| Java gateway or Spark connection error | Check JDK 17, JAVA_HOME, PYSPARK_PYTHON and the loopback settings. |
| Historical CSV not found | Download history and correct SOURCE in clean.py. |
| Missing data/splits/history.parquet | Run cleaning, feature generation and splitting. |
| Run compare_models.py setup first | Create the comparison bundle after preparing the split data. |
| Missing or invalid collection dates | Read collection_audit.csv, recover those dates and rerun comparison. |
| Requested date is outside the collection window | Use --date with a date from November 12 through December 11, 2026. |
| No completed advance results | Eligible timestamped forecasts and completed target prices are both required. |
| Inputs changed after the saved test | Preserve the original test record and reproduce in a separate experiment. |

## Notes

- Historical preparation, model selection and Spark benchmarks are setup or experiment tasks, not daily tasks.
- During the collection window, the nine-candidate daily routine is collect.py daily followed by compare_models.py daily.
- After the window ends, use dated backfills and the retrospective command for historical comparisons.
- Keep the comparison bundle frozen throughout an observation study.
- Commit code, README changes and reviewed reports. Keep raw data, models, virtual environments and secrets excluded.
- Use the dashboard's Refresh saved results button after generating new reports.

## Tool documentation

- [PySpark 4.0.1 installation](https://spark.apache.org/docs/4.0.1/api/python/getting_started/install.html)
- [Streamlit run command](https://docs.streamlit.io/develop/api-reference/cli/run)
- [GitHub Mermaid diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams)
