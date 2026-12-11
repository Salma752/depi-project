# A3 — Machine Learning and Forecasting

**Checkpoint:** A3-CP01 · **Execution branch:** `arena/922baa5b-retail-demand-sales-intelligen` · **Baseline:** `66dceb3a4c8ffecf0bf68ea23a990cd858255642` (tree `63305975281968b7fdacfd51333a5599f4766035`)

## Summary

Implemented a reproducible store-day sales regressor and 48-day fixed-origin inference path for the existing Rossmann processed data. The final refit is a scikit-learn `HistGradientBoostingRegressor` pipeline. It was selected using validation measurements and measured fitting cost: Random Forest produced the lowest validation RMSPE, but HistGradientBoosting was within 5% relative RMSPE of that result and was substantially quicker to fit. On the common 41,088-row chronological validation population, the selected model achieved **18.65% RMSPE**, compared with **47.57%** for the genuine Seasonal Naive baseline: **60.79% relative improvement**. This exceeds the 15% project target on this development validation window; it is not a claim about official test performance.

The official test has no Sales labels. The pipeline produced one finite, non-negative prediction for every test Id; 5,984 known closed-store rows were set to zero. No test-set error metrics are reported.

## Input contract review

Read the project documentation, the existing preprocessing/feature-engineering notebook, and the data understanding, cleaning, EDA, and preprocessing reports. The supplied processed files matched the expected contract:

| Input | Observed shape / schema | Use |
|---|---:|---|
| `data/processed/train_merged.csv` | 1,017,209 × 20; `Store`, `Date`, `Sales`, `Customers`, `Open`, calendar/promo fields and merged store metadata | Historical target and known historical covariates |
| `data/processed/test_merged.csv` | 41,088 × 19; includes `Id`, `Store`, `Date`, `Open`, calendar/promo fields; no Sales or Customers | Future prediction rows |
| `data/raw/store.csv` | 1,115 × 10; one row per Store | Authoritative store metadata; original missing values retained for fitted imputation |
| `data/raw/sample_submission.csv` | 41,088 × 2 (`Id`, `Sales`) | Official identity/order and output schema |

The row grain is one Store × Date, not product-level demand. There are 1,115 historical stores; official test covers 856 stores and 48 dates (2015-08-01–2015-09-17). Historical data runs 2013-01-01–2015-07-31. No input contract mismatch was found. Existing processed files were used without modifying them; A1's general cleaning work was not duplicated.

Across all historical rows, 172,817 records are closed with zero sales, 54 are open with zero sales, and 844,338 are open with positive sales. For the fixed training period, 963,689 store-day rows are available; 798,454 positive, open rows are used to fit development candidates. The 54 open-zero historical rows are retained in history and in the data but excluded from positive-sales regression fitting. They are not relabeled as closures. The validation window has 41,088 records: 5,826 known closed rows and 35,262 positive-sales rows (no open-zero rows in this particular window).

The existing processed test input carries `Open` for every row (11 Store 622 values are already filled by the upstream processed baseline according to the cleaning report). The ML code uses that supplied field only for the documented closed-store zero rule; callers must provide a trustworthy, cleaned `Open` value for this policy. Missing competition distance remains missing until the training-fitted imputer. Raw Store metadata overrides its copy embedded in merged rows so the original missingness and availability indicators are respected.

## Features and prediction-time availability

`src/feature_engineering.py` defines the single feature implementation shared by evaluation and inference. Its explicit predictor allowlist contains 28 columns:

- **Categorical:** `Store` (nominal identity, never ordinal), `StoreType`, `Assortment`, `StateHoliday`, `PromoInterval`.
- **Calendar:** `DayOfWeek` (Monday=1 through Sunday=7), `Year`, `Month`, `Day`, ISO `WeekOfYear`, `DayOfYear`, `IsWeekend`, actual first-day `IsMonthStart`, and actual last-day `IsMonthEnd`.
- **Promotion / holidays:** `Promo`, `Promo2`, `Promo2Established`, `Promo2RenewalMonth`, `Promo_x_Promo2Established`, `SchoolHoliday`, and `SchoolHoliday_Weekend`. Promo2 start is compared using the supplied ISO year/week. `PromoInterval` is interpreted only as recurring renewal/start months, not as the only period when a program is active; no unsupported “active in renewal months only” feature is used.
- **Store / competition:** `CompetitionDistance`, `CompetitionAgeMonths`, `HasCompetitionDistance`, `HasCompetitionInfo`, and `HasPromo2Info`. Invalid/sentinel 1900 competitor years and unknown dates stay unavailable. Numeric imputation is fitted only inside the model pipeline on its fit rows.
- **Historical sales:** exact-date `Sales_Lag_49` and `Sales_Roll7_Lag49`, the mean over observed calendar dates `t−55` through `t−49`. Missing Store/Date observations remain missing, never invented as zero.

`Sales` and `Customers` are excluded from the predictor frame by construction. `Id`, `Date`, and `Open` are retained only as identity/policy fields; none is a model predictor. No target-encoding or learned historical aggregates are fitted from validation/test.

### Leakage safeguards

The public `build_features(history_df, forecast_df, store_df, forecast_origin)` rejects history after origin and future dates outside the next 48 calendar days. For each forecast date, lag sources are joined by Store and actual calendar date. The latest possible source date is origin−1 because the forecast horizon is capped at 48 days while the lag is 49. The rolling window is earlier still. Training rows use the same 49-day date lookup, so a row at date `t` only reads its own earlier `t−49` and `t−55…t−49` source dates. No actual validation-window sales are read when constructing validation features. A direct test changes same-window Sales and Customers values and verifies feature equality.

## Split, baseline and training policy

- **Development training labels:** 2013-01-01 through 2015-06-13; 963,689 store-day rows, 798,454 eligible `Open=1 & Sales>0` model records.
- **Primary development validation:** 2015-06-14 through 2015-07-31 inclusive (48 days), restricted to the official 856-store population; 41,088 rows, complete expected coverage.
- **Official future prediction:** 2015-08-01 through 2015-09-17 inclusive (48 days), 41,088 rows.
- Every baseline/candidate is compared on the same complete validation rows. No random split is used.
- Predictions are clipped at zero; known `Open=0` is exactly zero for the baseline and every regression candidate. MAE/RMSE/R2 include all validation rows. RMSPE is `100 × sqrt(mean(((prediction−actual)/actual)^2))` over actual Sales > 0 only; the zero-actual exclusion count is reported.

**Seasonal Naive:** predict Sales for the same Store at exact date `t−49`. If that historical date is unavailable, use the positive historical same-store/same-weekday median; then the positive global same-weekday median; then the positive global median (or zero if history is empty). Historical records are constrained to the applicable origin. It is not a fitted regressor.

**Training zero policy:** only open positive Sales labels train regression estimators. Closed and open-zero rows remain historical observations for dated lags. Closed validation/test rows receive zero only when the supplied Open flag is known closed. Open zero-sales validation records, if present in future windows, remain scored for MAE/RMSE and are excluded only from RMSPE.

## Candidate comparison (measured)

All metrics below are measured on the same 41,088 validation rows (35,262 positive actuals; 5,826 zero actuals excluded from RMSPE). Fit seconds are development candidate fit time from the full eligible development frame; Random Forest internally uses the bounded bootstrap sample below.

| Candidate | Configuration | Fit sec | MAE | RMSE | RMSPE | R² | RMSPE improvement vs baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | exact same-store `t−49`; documented history-only fallback | 0.00 | 2,165.76 | 3,217.42 | 47.57% | 0.239 | — |
| Ridge | `alpha=10`; sparse one-hot categoricals; median-imputed numeric values | 3.74 | 1,587.02 | 2,144.58 | 35.83% | 0.662 | 24.67% |
| Random Forest | 8 trees; depth 16; leaf 30; max features 0.8; `max_samples=0.25`; `n_jobs=-1`; seed 42 | 72.44 | 777.24 | 1,144.88 | **18.23%** | 0.904 | **61.68%** |
| HistGradientBoosting | 60 iterations; 31 leaves; learning rate 0.08; leaf 40; L2 1.0; low-cardinality one-hot plus dense numeric features; Store ID omitted rather than treated ordinal | 15.05 | **770.74** | **1,126.16** | 18.65% | **0.907** | 60.79% |

**Selection:** the Random Forest has the minimum candidate RMSPE. To avoid a disproportionate runtime cost for a small measured metric difference, the reproducible selection rule is: among candidates within 5% *relative* RMSPE of the best, select the fastest measured fit (RMSE breaks runtime ties). HistGradientBoosting's RMSPE is 2.31% relatively above the minimum, inside the 5% band; its candidate fit took 15.05 seconds versus 72.44 seconds for the bounded forest. It also measured lower MAE/RMSE and slightly higher R². HistGradientBoosting was therefore selected. The winner was refit on 844,338 eligible positive/open rows from the full historical period through 2015-07-31; measured full-history refit was 15.83 seconds.

**Resource note:** an initial 40-tree, full-sample Random Forest experiment took 1,624.99 seconds on the development training data. It was too expensive to justify as the final candidate and the command timed out during its attempted final refit. Those preliminary metrics are not mixed into the comparison above. The final Random Forest candidate is bounded to 8 trees and 25% bootstrap samples; final full-history training uses the selected HistGradientBoosting model. The successful complete train/evaluate/test-prediction run took about 133 seconds in this environment.

## Error analysis and model interpretation

- **Actual-sales quartiles:** selected-model MAE/RMSPE were $404.80 / 33.98% (Q1 low), $669.02 / 17.06% (Q2), $763.94 / 14.18% (Q3), and $1,245.22 / 14.21% (Q4 high). Q1 includes the 5,826 closed-store validation rows; zero actuals are excluded from RMSPE but not MAE/RMSE.
- **Promotion:** no-promo MAE $594.59, RMSE $930.44, RMSPE 20.29% (23,968 rows); Promo MAE $1,017.36, RMSE $1,353.44, RMSPE 16.74% (17,120 rows). These are descriptive error slices, not a causal claim.
- **Store differences:** across 856 stores × 48 records, lowest store-level MAE was Store 520 at $322.81 (RMSPE 14.55%). Store 909 had the highest MAE at $3,703.45 (RMSE $7,142.83; RMSPE 68.42%; 27 positive actuals out of 48). Per-store results are in `validation_error_analysis.csv`.
- **Permutation interpretation:** on a deterministic 1,000-row validation sample with two repeats, the largest measured RMSE increases when shuffled were `Sales_Lag_49`, `Sales_Roll7_Lag49`, `Promo`, `DayOfWeek`, and `Day`. This is model reliance on this validation sample, not causal feature impact. Full details are in `feature_importance.csv` and the figure.

## Test prediction coverage

Generated 41,088 predictions for 41,088 unique official test Ids; no missing values; 5,984 known closed rows are zero. `submission.csv` has exactly `Id,Sales` and preserves `sample_submission.csv` Id order. Predictions are finite and non-negative. Test Sales labels are unavailable, so **no official-test MAE/RMSE/RMSPE/R² is calculated or claimed**.

## Modules, outputs and return values

- `src/feature_engineering.py`
  - `build_features(...) -> DataFrame`: Store, Date, optional Id/Open policy fields, and 28 model predictors; never Sales or Customers.
  - `build_training_features(labeled_df, store_df) -> DataFrame`: internal causal supervised-row feature builder.
- `src/evaluate.py`
  - `evaluate_predictions(actual, predicted) -> dict`: `MAE`, `RMSE`, `RMSPE` (percent), `R2`, record count, positive actual count and zero count excluded from RMSPE.
- `src/train.py`
  - `chronological_split(...) -> (development, validation)`.
  - `train_models(processed_dir, raw_dir, models_dir, metrics_dir) -> dict`: comparison DataFrame, selected name, row counts, validation predictions DataFrame, test submission DataFrame, saved model path and prediction coverage.
- `src/predict.py`
  - `predict_sales(model_dir, history_df, forecast_df, store_df, forecast_origin) -> DataFrame`: Store, Date, PredictedSales and Id when supplied. Requires Open for the closure rule and rejects forecast horizons outside 1–48 days.
  - `generate_test_predictions(...) -> DataFrame`: writes `test_predictions.csv` and official `submission.csv`; returns `Id,Sales` in sample order.

Generated outputs:

- `reports/metrics/model_comparison.csv`
- `reports/metrics/validation_predictions.csv`
- `reports/metrics/validation_error_analysis.csv`
- `reports/metrics/feature_importance.csv`
- `reports/metrics/prediction_coverage.json`
- `reports/metrics/test_predictions.csv`
- `reports/metrics/submission.csv`
- `reports/figures/ml_validation_actual_vs_predicted.png`
- `reports/figures/ml_feature_importance.png`
- Local-only model files: `models/selected_model.joblib`, `models/training_metadata.json` (not committed)

## Tests and reproduction

Automated tests: **9 passed**. Coverage includes fixed split boundaries, calendar-date lag and rolling window, missing-day non-zero behavior, future-window Sales/Customers leakage, metric formulas and RMSPE zero exclusion, unsupported horizon/history guards, closed-store zeros, finite/non-negative output, model save/load consistency, and official test Id coverage/order. `python -m compileall -q src tests` and `git diff --check` also pass.

From the repository root, with dependencies installed:

```bash
python -m pytest -q tests/test_machine_learning.py
python -m src.train
```

The training command regenerates the model, all CSV/JSON metrics and predictions, and both figures. The saved model and generated prediction tables are intentionally not included in the source publication; run the command to recreate them. The final inference artifact is small, but it is still a generated model binary, so it remains local.

## Dependencies and constraints

No additional model framework is required. The implementation uses pandas, NumPy, scikit-learn, joblib and Matplotlib, all already represented in the repository's shared requirements. Tests use pytest. This run was executed on Python 3.11.2 with NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0, Matplotlib 3.11.2 and pytest 9.2.0. The shared `requirements.txt` was not changed (write-scope restriction); Central Engineering should align the root pins with the actually tested environment before the integrated reproduction run.

## Limitations

- This is a fixed-origin forecast; no observed Sales from within the 48-day forecast window are consumed. It is not a recursive daily update system.
- Historical Sales patterns and Promo features can shift; validation is one contiguous development window, not multiple independent holdouts.
- Open-state availability depends on the supplied processed input; this module does not reconstruct store-operation facts.
- A 49-day lag may be absent where historical Store/Date rows are missing; imputation or the baseline history-only fallback handles that without treating a missing date as zero.
- Promotion comparisons/feature importance are not causal analyses.
- Dataset is store-level, not SKU/product-level. No future Customers, separate API, cloud deployment, Streamlit, deep learning or automatic data-cleaning pipeline is included.
