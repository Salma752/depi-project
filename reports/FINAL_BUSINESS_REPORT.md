# Retail Demand & Sales Intelligence Platform
## Final business and technical report — DEPI Data Science & AI capstone

### Executive summary

This educational platform combines historical retail sales analytics, relational SQL and fixed-origin forecasting using the Rossmann Store Sales dataset. The system supports store-level demand planning and evidence-based exploration of calendar, promotion and store differences. It is not a product-level inventory optimization or live POS system.

The verified historical dataset contains 1,017,209 observed store-days across 1,115 stores, with 5,873,180,623 recorded sales units. The selected HistGradientBoosting regressor achieved validation RMSPE 18.65%, R² 0.90673, and 60.79% relative RMSPE improvement versus a Seasonal Naive baseline, exceeding the proposed 15% target. The final pipeline generated all 41,088 official forecast rows. No official test accuracy can be calculated because its actual sales labels are unavailable.

### 1. Data source, scope and quality

Source: [Kaggle Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data). Historical period: January 1, 2013–July 31, 2015. Official forecast: August 1–September 17, 2015 (48 days, 856 stores). Four original CSV files: train, store, test and sample_submission. Raw data are preserved. The dataset license is subject to competition rules; public redistribution permission has not been established.

| Dataset | Rows | Columns after cleaning/merge |
|---|---:|---:|
| Historical merged | 1,017,209 | 20 |
| Official forecast inputs | 41,088 | 19 |
| Store metadata cleaned | 1,115 | 12 |

The analytical grain is one store and calendar date. No product, SKU, geographic region, inventory stock, margin or costs are supplied. Sales are reported in dataset units, without assuming a currency.

Quality decisions: unique Store and Store/Date keys; many-to-one left merge; StateHoliday treated as text; three missing competition distances filled with median 2,325 m for descriptive analysis; invalid competition year 1900 marked unknown; missing timing fields represented with explicit availability flags. Eleven missing test Open values for Store 622 estimated from historical weekday opening behavior. All 172,817 observed closed rows and 54 open-zero rows retained. The 33,121 absent Store/Date pairs are unknown and not fabricated. Cleaned merged data have no missing cells or duplicate keys. For modeling, original store missingness is restored from raw metadata before train-fitted imputation.

### 2. System architecture and data dictionary

Raw CSV → profile/validate → clean and merge → SQLite and analytics → time-safe features → candidate evaluation → final refit and saved pipeline → forecasts and dashboard-ready outputs.

SQLite relations:
- stores: Store (PK), StoreType, Assortment, CompetitionDistance, competition opening month/year, Promo2, start week/year, interval, timing availability flags.
- daily_sales: Store (FK), Date (composite PK with Store), DayOfWeek, Sales, Customers, Open, Promo, StateHoliday, SchoolHoliday.
- forecast_inputs: Id (PK), Store (FK), Date (unique with Store), DayOfWeek, Open, Promo, StateHoliday, SchoolHoliday; no Sales or Customers.

Sales is the nonnegative target; Customers is historical-only. Open and Promo are binary; StateHoliday is categorical (0/a/b/c); SchoolHoliday is binary. StoreType and Assortment are nominal attributes; PromoInterval denotes renewal months, not exclusive active months. Date supports calendar features, while Id identifies official output rows. See A1 report and schema.sql for detailed implementation. SQLite has 18 verified queries for trends, stores, categories, promotion, holiday, operating status and forecast coverage. The database is generated locally rather than committed.

### 3. Business findings

| Measure | Value |
|---|---:|
| Total recorded sales | 5,873,180,623 |
| Mean sales per observed store-day (includes closure) | 5,773.82 |
| Mean sales per observed open store-day | 6,955.51 |
| Open store-days | 844,392 |
| Closed store-days | 172,817 |
| Historical customer visits | 644,041,755 |

**Promotion planning.** Open-day average Sales were 8,228.28 on Promo days versus 5,929.41 without Promo (38.77% higher descriptively). In 5,575 matched store-weekday groups with at least 20 open observations in each state, mean difference was 2,276.80 and 5,572 groups had positive differences. Promotion timing and store/calendar mix may confound the relationship. Use the findings to prioritize controlled tests and staffing reviews, not to promise causal uplift.

**Store benchmarking.** Common-calendar-date open-day averages (757 dates represented by every store) distinguish underlying store-day performance from total-sales exposure. Stores 817, 262 and 1114 are leading performers under this measure; SQL total-sales ranking instead starts with 262. StoreType b has a higher mean of per-store common-date averages (10,051.03 versus 6,877.71 for a), but only 17 stores belong to b. Benchmark comparable stores, account for sample size and operating days, and investigate practices rather than assuming category causes performance.

**Seasonality and operating plans.** Pooled open-day SQL means show December 8,608.96 versus August 6,648.98. Separate EDA seasonality uses a 934-store complete-coverage cohort. Sunday opening rate is roughly 2.5%, so its conditional mean is not a broadly representative demand measure. Review holiday staffing and replenishment scenarios using local opening schedules and forecast results.

**Customers and competition.** Historical open-day Spearman correlation of Customers and Sales is 0.83187; Customers is not available in future inputs and must not be used as a future feature. Store-level distance/sales correlation is weak (-0.03377); this does not prove that competition has no effect. These are descriptive signals, not causal estimates.

See the [analytics report](A2_business_analytics.md) and ten EDA charts in [figures](figures/). Key visuals: [sales trend](figures/eda_sales_trend.png), [store performance](figures/eda_store_performance.png), [promotion comparison](figures/eda_promotion_comparison.png), [seasonality](figures/eda_monthly_seasonal_sales.png).

### 4. Forecast design and model selection

Development training uses records through June 13, 2015 (798,454 positive open fit rows); chronological validation is June 14–July 31, 2015, restricted to the same 856-store population (41,088 rows, 35,262 positive actuals). All candidates use this same window.

The 28-feature allowlist combines calendar, promotion/holiday, store/competition, and historical sales features. HistGradientBoosting omits high-cardinality Store identity rather than treating it as ordinal. Exact-calendar lag 49 and rolling mean from t−55 through t−49 stay before origin for the 48-day horizon. No future Sales, Customers or Id are predictors. Encoding/imputation fit only on training data. Missing history is not synthesized. Closed rows receive deterministic zero predictions, and predictions are clipped nonnegative.

Seasonal Naive uses t−49 same-store Sales with history-only weekday/global median fallbacks. Ridge, bounded Random Forest and histogram gradient boosting are regression candidates. Random Forest has best RMSPE; histogram boosting is selected by fastest measured fit among candidates within 5% relative RMSPE of the best. It also has best MAE, RMSE and R² in this experiment.

| Candidate | MAE | RMSE | RMSPE (%) | R² |
|---|---:|---:|---:|---:|
| Seasonal Naive | 2,165.76 | 3,217.42 | 47.57 | 0.23869 |
| Ridge | 1,587.02 | 2,144.58 | 35.83 | 0.66176 |
| Random Forest | 777.24 | 1,144.88 | 18.23 | 0.90360 |
| HistGradientBoosting | 770.74 | 1,126.16 | 18.65 | 0.90673 |

MAE and RMSE measure absolute-error magnitude in sales units (RMSE weights larger errors more); R² measures explained variation relative to the mean predictor, not classification accuracy. RMSPE = 100 × sqrt(mean(((prediction−actual)/actual)^2)), restricted to actual Sales > 0. Other reported metrics include all validation rows. Relative improvement = 1 − 18.6500084/47.5679797 = 60.79%.

The final model refits on 844,338 eligible positive/open full-history records and produces 41,088 nonnegative finite predictions in sample submission Id order, including 5,984 known closed rows set to zero. The saved joblib pipeline was reloaded and predictions matched on the local run. [Model report](A3_machine_learning.md), [actual/predicted figure](figures/ml_validation_actual_vs_predicted.png), [feature importance](figures/ml_feature_importance.png). Feature importance describes model behavior, not causal drivers.

### 5. Verification and reproducibility

Windows x64 Python 3.11.9 verification on December 10–11, 2026:
- 28/28 tests passed with clean exit.
- Full data/SQL/EDA/ML workflow passed in 4m28s; 3 tables, 18 queries, 10 EDA figures; DB integrity and raw/track preservation passed.
- Local metrics reproduced published results (minor Ridge numerical difference); independent validation metric formulas matched recorded values.
- CLI data, analytics and prediction passed; saved-model forecast reproduced earlier submission.
- All five notebooks, 108 code cells, executed without errors in an isolated copy.
- Local-only Streamlit harness passed all 9 page checks, including live open/closed forecast, closed what-if, SQL and DB health. The official team dashboard is separate; manual visual usability/timing not established.

See README for installation and commands. Core dependency versions are documented; optional notebook tooling passed locally. CLI train/all dispatch not separately executed, although the underlying training function passed twice. Model binaries, full prediction CSVs and generated database are local reproducible artifacts. No production API or deployment is required.

### 6. Recommendations, limitations and future work

Use forecasts as a planning input alongside current opening schedules, stock availability and manager judgment. Prioritize calendar and promotion-related staffing scenarios, coverage-aware store benchmarking and periodic forecast error checks if new labeled data become available. Product-level stock decisions need SKU-level demand, inventory and cost data not present here. No causal, stockout-reduction, revenue-lift or ROI guarantee is supported. Model evidence comes from a single 48-day historical holdout; performance may change under demand drift. Timing-based winner selection can vary across machines.

Future work: rolling-origin backtesting, prediction intervals, additional actual future sales data, richer inventory/product/location variables when legitimately available, and dashboard usability testing. Keep these separate from the verified MVP.

### 7. Delivery status and references

Core engineering is verified. Final slides and 16:9 infographic are prepared; binary delivery publication and main publication are pending; official dashboard delivery belongs to the team. The documented December 4, 2026 planned deadline has passed; no on-time submission claim is made. Kaggle access and redistribution terms must be confirmed before external sharing.

References: [Rossmann competition data](https://www.kaggle.com/competitions/rossmann-store-sales/data); repository Project_Documentation.pdf, [A1 data engineering](A1_data_engineering.md), [A2 analytics](A2_business_analytics.md), [A3 modeling](A3_machine_learning.md), [local verification](CENTRAL_LOCAL_VERIFICATION.md), [final preparation verification](CENTRAL_FINAL_PREPARATION.md), [criteria matrix](../CRITERIA_MATRIX.md).
