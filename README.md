# Retail Demand & Sales Intelligence Platform

Store-day sales analytics, SQL and fixed-origin sales forecasting using the Rossmann Store Sales dataset. This repository contains the data, reusable Python modules, SQLite schema and queries, notebooks, and measured development-validation reports. The Dash dashboard presents historical analysis, validation results and 48-day forecasts by store.

## Quick start (Windows PowerShell)

Use Python 3.11 x64. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests --basetemp "$PWD\outputs\pytest-temp"
.\.venv\Scripts\python.exe main.py --output-dir outputs
$env:ROSSMANN_OUTPUT_DIR = "outputs"
.\.venv\Scripts\python.exe app.py
```

The test temp directory is dedicated to pytest and may be replaced by pytest. Use an isolated path if running concurrent tests. The core pins were verified on Windows with Python 3.11.9; CLI help, data, analytics and prediction stages passed on the integrated Windows environment; CLI train/all dispatch was not separately exercised (training itself passed in the full pipeline and notebook 05). Do not use a model artifact from an untrusted source.

### Run individual stages

```powershell
.\.venv\Scripts\python.exe main.py --stage data --output-dir outputs
.\.venv\Scripts\python.exe main.py --stage analytics --output-dir outputs
.\.venv\Scripts\python.exe main.py --stage train --output-dir outputs
.\.venv\Scripts\python.exe main.py --stage predict --output-dir outputs
```

The training stage compares models, refits the selected model and generates official forecast predictions. Prediction-only reuses that saved model. Re-running stages may replace generated outputs; use a new output directory to preserve a previous run. The existing processed CSVs and reports are retained as historical snapshots.

## Repository layout

- `data/raw/`, `data/processed/`: original and published cleaned data.
- `src/`: profiling, cleaning, SQLite, analytics, features, training, evaluation and prediction.
- `database/`: SQLite schema and 18 analytical queries.
- `notebooks/`: five notebooks spanning data understanding through forecasting.
- `reports/`: detailed reports, published evaluation summaries and figures.
- `tests/`: 28 automated tests.
- `outputs/`: generated data, database, figures, metrics, forecasts and models (ignored by Git).

## Verified reference results

Integrated revision `95e4fd9ae106711343c677dd0ef11bc281acff3c` was run locally on Windows with 28/28 tests passing, all 18 SQL queries executed, and saved-model reload/inference verified. See [local verification record](reports/CENTRAL_LOCAL_VERIFICATION.md).

| Metric | Value |
|---|---:|
| Historical store-days | 1,017,209 |
| Stores | 1,115 |
| Total recorded sales | 5,873,180,623 |
| Forecast rows | 41,088 |
| Validation RMSPE (HistGradientBoosting) | 18.65% |
| Validation R² | 0.90673 |
| Relative RMSPE improvement vs Seasonal Naive | 60.79% |

The reference winner was HistGradientBoosting (fastest fit within 5% relative RMSPE of the minimum). Timing-based selection can vary by machine. Historical training ends July 31, 2015; official forecast dates are August 1–September 17, 2015. Development validation is June 14–July 31, 2015, with training through June 13. The official test labels are unavailable. R² is not classification accuracy. Store closures are handled by a deterministic zero prediction policy. Sales units follow the source dataset; product, category and geographic region data are unavailable. Store type and assortment are supported descriptive dimensions, not product or regional substitutes. Promotion effects are descriptive, not causal.

## Run the Dash dashboard

From the repository root, after installing `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:8050/](http://127.0.0.1:8050/). The dashboard uses the historical data in `data/processed/` and saved ML results in `reports/metrics/` by default. The Forecasting tab reads `test_predictions.csv` and shows all 48 days for the selected store. Store type, assortment and date filters apply to historical analysis. ML Results uses the fixed validation window.

If the snapshot is missing the generated prediction files, build a complete run and point Dash to that output directory:

```powershell
.\.venv\Scripts\python.exe main.py --stage data --output-dir outputs
.\.venv\Scripts\python.exe main.py --stage train --output-dir outputs
$env:ROSSMANN_OUTPUT_DIR = "outputs"
.\.venv\Scripts\python.exe app.py
```

To return to the snapshot, remove the `ROSSMANN_OUTPUT_DIR` environment variable and restart Dash. The WSGI entry point is `app:server`. For local execution, `HOST` and `PORT` override the defaults.

## Notebooks

Install optional notebook tools with `python -m pip install -r requirements-notebooks.txt` inside the virtual environment. Launch Jupyter from the repository root and run the notebooks in numeric order, with the notebook working directory set to `notebooks/`. Use a disposable clone or copy: notebook 02 writes processed data, notebook 03 writes reports, and notebook 05 runs training and writes model/metrics artifacts. All five notebooks (108 code cells) executed successfully in an isolated Windows worktree.

## Detailed reports

[A1 Data Engineering](reports/A1_data_engineering.md) · [A2 Business Analytics](reports/A2_business_analytics.md) · [A3 Machine Learning](reports/A3_machine_learning.md)

See the [final business report](reports/FINAL_BUSINESS_REPORT.md) and [pipeline verification record](reports/CENTRAL_LOCAL_VERIFICATION.md). The historical evidence in delivery/evidence/ includes a separate dashboard build.

## Dataset access

Source: [Kaggle Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data). Obtain the four CSV files from the original competition after accepting applicable rules; put them in `data/raw/`. Kaggle lists the data license as subject to competition rules. Public redistribution permission has not been established; keep the repository access restricted and confirm permitted sharing with the team before distribution. Do not assume that existing tracked CSVs confer redistribution rights.
