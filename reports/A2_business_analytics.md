# A2 — Retail Demand Business Analytics and EDA

**Status:** completed on the assigned Arena execution branch for independent review.
**Analysis input:** `data/processed/train_merged.csv` only.
**Scope:** descriptive analytics on the existing processed baseline; no data cleaning, prediction model, application, or deployment work.

## Executive summary

The processed table contains **1,017,209 observed store-days** for **1,115 stores** over **942 calendar dates**, from 2013-01-01 through 2015-07-31. The file has **20 columns**, no missing values, and no duplicate `(Store, Date)` keys. The all-store-by-calendar-date product is 1,050,330 pairs, leaving **33,121 unobserved pairs**. Those records are unknown—not known closures or zero-sales days—and were not created or imputed.

Total recorded `Sales` is **5,873,180,623 dataset units**. Mean Sales is **5,773.82 per observed row**, including observed closed rows, versus **6,955.51 per observed open store-day**. The different values have different denominators. Store comparisons use open-day means over the **757 calendar dates with records for every store**, with the number of open days retained alongside each mean.

Daily Promo is associated with higher open-day Sales in the aggregate and in matched store-weekday groups, but the data are observational and do not estimate a causal lift. State-holiday opening rates are very low; holiday means conditional on being open are based on few observations for some categories. The historical Sales–Customers Spearman correlation is **0.8319**, but `Customers` is absent at future prediction time and is explicitly excluded as a future prediction input.

## 1. Scope, input, and method

The implementation reads the A1-processed `train_merged.csv` without modifying it or repeating A1 cleaning. `src/analytics.py` provides reusable loading, KPI, trend, store, promotion, figure, and end-to-end analytics functions. Importing the module does not load data or run an analysis. Figures are made with Matplotlib and saved with the headless `Agg` backend.

The loader checks the complete 20-column processed schema, parses dates, preserves `StateHoliday` as text (including category `"0"`), requires nonmissing key analytics fields, rejects duplicate store/date keys, and checks that `Open` is binary. The notebook additionally checks date/weekday consistency and reports missingness by column.

### Denominators used in the report

| Measure | Definition |
|---|---|
| Total recorded Sales | Sum of Sales on rows actually present in the processed file. |
| Mean Sales per observed row | Mean Sales across observed rows, including rows with `Open=0`. |
| Mean Sales per observed open store-day | Mean Sales only where an observed row has `Open=1`, including any open rows with zero Sales. |
| Open/closed store-days | Observed row counts with `Open=1` or `Open=0`; not unique calendar-day counts. |
| Calendar dates observed | Distinct dates present in the file; this differs from the number of store-day rows. |
| Unobserved Store/Date pairs | Difference between the all-stores × inclusive-date-span reference product and observed rows. This is a coverage diagnostic only, not an assertion that every pair should exist. |
| Store ranking mean | Per-store mean Sales on observed open days within dates represented for every store; the open-day count is reported with the mean. |
| Store-type/assortment mean | Equal-weight average of the per-store common-date means within each category, not a pooled store-day mean. |

## 2. Dataset quality and coverage

| Check | Result |
|---|---:|
| Rows / columns | 1,017,209 / 20 |
| Stores | 1,115 |
| Observed calendar dates | 942 |
| Inclusive date span | 942 days |
| Missing cells | 0 |
| Duplicate `(Store, Date)` rows | 0 |
| `DayOfWeek` disagreement with `Date` | 0 rows |
| Potential store/date pairs in the overall date span | 1,050,330 |
| Unobserved store/date pairs | 33,121 |
| Stores with a record on every date in the span | 934 |
| Dates represented for every store | 757 |

A missing pair is not converted to `Open=0` or `Sales=0`. The 934-store full-coverage cohort is used for the month-of-year summary; common-date store comparisons use the 757 dates with a record for all 1,115 stores. These are separate coverage rules for separate comparisons.

## 3. Sales KPIs and operating patterns

| KPI | Result |
|---|---:|
| Total recorded Sales | 5,873,180,623 |
| Mean Sales per observed row | 5,773.82 |
| Observed open store-days | 844,392 |
| Observed closed store-days | 172,817 |
| Mean Sales per observed open store-day | 6,955.51 |
| Historical Customers total | 644,041,755 |
| Open rows with zero Sales | 54 across 41 stores |

The 54 open/zero-Sales rows remain open rows; they are not reclassified as closures. Store-day totals and means use only observations in the input. No absent records were treated as zero in these calculations.

### Time and seasonality

Month-of-year means for the 934 stores with complete calendar-date coverage were highest in **December (8,662.71)**, followed by **November (7,245.36)** and **May (7,159.78)**. The lowest month-of-year means were **September (6,586.39)** and **January (6,598.17)**. The year-month trend uses all available observed stores and may vary with store coverage. The month-of-year aggregation spans the years represented in this dataset; 2015 ends in July, and holiday/calendar effects are not controlled away.

Sunday illustrates why opening rates should accompany conditional sales means: only **3,593 of 144,730 observed Sunday store-days were open** (2.48%). Mean Sales on those open Sundays was 8,224.72, but that is a selected subset of stores/days, not a representative mean for all stores on Sundays. Saturday had the highest observed open rate (99.54%) and an open-day mean of 5,874.84.

## 4. Store, store-type, and assortment comparisons

### Common-date store ranking

| Store | Mean Sales per open store-day on common dates | Open days in common-date window | Date coverage |
|---:|---:|---:|---:|
| 817 | 21,916.14 | 629 | 100% |
| 262 | 20,738.62 | 757 | 100% |
| 1114 | 20,577.78 | 629 | 100% |
| 307 | 2,681.59 | 628 | 100% |
| 543 | 2,809.01 | 626 | 100% |
| 198 | 2,870.36 | 628 | 100% |

The table includes the top three and bottom three stores by the common-date open-day mean. Historical total Sales is available in `reports/analytics/store_performance.csv` for context but is not the ranking measure. The common-date method reduces calendar-coverage differences; the open-day counts still differ because stores have different observed operating patterns.

### Store categories

| Category | Stores | Mean of per-store common-date open-day means | Median of per-store means |
|---|---:|---:|---:|
| StoreType `a` | 602 | 6,877.71 | 6,443.45 |
| StoreType `b` | 17 | 10,051.03 | 9,742.02 |
| StoreType `c` | 148 | 6,871.83 | 6,598.81 |
| StoreType `d` | 348 | 6,779.91 | 6,637.74 |
| Assortment `a` | 593 | 6,578.12 | 6,231.72 |
| Assortment `b` | 9 | 8,459.49 | 7,525.77 |
| Assortment `c` | 513 | 7,233.38 | 6,867.42 |

The small `b` categories (17 stores for StoreType and 9 for Assortment) need extra caution. Categories are labels, not numerical scales, and these descriptive differences do not establish that category membership causes higher or lower Sales.

## 5. Promotions

### Daily Promo

| Promo | Observed rows | Open store-days | Open rate | Mean Sales per open store-day |
|---:|---:|---:|---:|---:|
| 0 | 629,129 | 467,496 | 74.31% | 5,929.41 |
| 1 | 388,080 | 376,896 | 97.12% | 8,228.28 |

For a more comparable descriptive view, 5,575 `(Store, weekday)` groups had at least 20 observed open days in each Promo state. The mean within-group difference (Promo minus no Promo) was **2,276.80**; it was positive in **5,572 groups (99.95%)**, with a median difference of **1,999.82**. This is not a randomized comparison: promotion timing may be related to expected demand, calendar conditions, or store operations. It is not a causal estimate, guaranteed sales lift, or basis for claiming inventory savings or financial improvement.

### Promo2

Across stores, the open-day mean was **7,350.56** for non-members (423,307 open days) and **6,558.39** for Promo2 members (421,085 open days). This is a between-store descriptive comparison and should not be read as a Promo2 effect.

Within the 571 eligible Promo2 stores after their recorded start week, the average store-level Sales mean in listed restart months was **6,522.89**, compared with **6,645.64** in other months; the mean within-store difference was **−122.75**, and 25.04% of stores had a higher mean in the listed restart months. Each interval group required at least 20 open observations. `PromoInterval` lists months when a campaign is renewed; it does not indicate that the promotion is active only in those months. These comparisons are descriptive, not causal.

## 6. Holidays

| StateHoliday | Observed rows | Open store-days | Open rate | Mean Sales when open |
|---|---:|---:|---:|---:|
| `0` (none) | 986,159 | 843,482 | 85.53% | 6,953.52 |
| `a` (public) | 20,260 | 694 | 3.43% | 8,487.47 |
| `b` (Easter) | 6,690 | 145 | 2.17% | 9,887.89 |
| `c` (Christmas) | 4,100 | 71 | 1.73% | 9,743.75 |

| SchoolHoliday | Observed rows | Open store-days | Open rate | Mean Sales when open |
|---:|---:|---:|---:|---:|
| 0 | 835,488 | 680,935 | 81.50% | 6,896.78 |
| 1 | 181,721 | 163,457 | 89.95% | 7,200.18 |

The state-holiday open rates are very low, and Easter/Christmas open-day samples are especially small. Their conditional means should not be generalized to all stores or treated as stable holiday demand estimates. School-holiday results are also observational and may overlap with season, date, and store mix.

## 7. Competition and Customers

- Store-level Spearman correlation between CompetitionDistance and the common-date open-day Sales mean: **−0.03377** across 1,115 stores with positive distances and a comparable Sales mean. This is a weak descriptive association; it is not evidence that competition has no effect.
- Competition timing information is marked available for **760 stores** and unavailable for **355**. This flag concerns timing information, not whether CompetitionDistance itself was imputed.
- The preceding A1 cleaning report documents three original missing CompetitionDistance values filled with the **2,325 m median**. `train_merged.csv` has no separate distance-imputation flag, so this analysis cannot remove those imputed distances from the correlation.
- Spearman correlation between historical Sales and Customers on open store-days is **0.83187**. Mean Customers per open store-day was **762.73**. Customers is unavailable in the future test data, so this analysis treats it as historical EDA only and excludes it from prediction features.

## 8. Figures and tabular outputs

Ten headless-safe Matplotlib figures are generated under `reports/figures/`:

1. `eda_sales_distribution.png` — observed open-store-day Sales distribution.
2. `eda_sales_trend.png` — daily open-day mean and 30-calendar-day rolling mean.
3. `eda_monthly_seasonal_sales.png` — monthly series plus consistent-cohort month-of-year means.
4. `eda_weekday_sales.png` — open-day means and observed opening rates on separate panels.
5. `eda_store_performance.png` — top/bottom common-date store means.
6. `eda_store_type_assortment.png` — store-level category means with store counts.
7. `eda_promotion_comparison.png` — daily Promo and Promo2 membership means, clearly descriptive.
8. `eda_holiday_comparison.png` — conditional open-day means and observed open rates.
9. `eda_competition_distance.png` — distance versus common-date store mean, with Spearman summary.
10. `eda_customer_sales.png` — historical Customers/Sales relationship, labelled as unavailable for future prediction.

`reports/analytics/` contains **18 CSV summary tables** (daily/monthly/weekday/seasonal trends, store and category summaries, promotion and holiday summaries, competition summaries, and customer summary) plus `kpis.json`. These files are derived summaries, not additional cleaned datasets.

## 9. Tests, notebook execution, and reproduction

- `python -m compileall -q src tests`: passed.
- `pytest`: **10 passed**. Tests cover observed/open/closed denominators, closed-row handling, daily aggregation, common-date store ranking, daily Promo and Promo2 group counts, minimum-count matched comparisons, empty inputs, CSV loading/schema/category preservation, duplicate-key rejection, figure generation (including empty data), and end-to-end output writing.
- `notebooks/03_exploratory_data_analysis.ipynb`: **10/10 code cells executed**, no notebook error outputs, and no cell-level warnings. The notebook now delegates to the shared analytics implementation and displays its outputs/figures. The local kernel launcher printed a TCP transport advisory to stderr; it did not interrupt or alter notebook execution.
- Independent verification: primary totals, missingness/duplicates, coverage, open/closed means, store rankings, seasonal/category summaries, promotion/Promo2 comparisons, holiday means, and rank correlations were recomputed directly from `train_merged.csv` without importing `src.analytics`; reported values matched.
- The prior notebook used `seaborn.histplot`. A headless sample reproduction with Seaborn 0.13.2 and Matplotlib 3.11.2 passed, so no failure was reproduced. The revised notebook uses the shared Matplotlib implementation for the generated histogram and other figures.

Test and notebook execution environment: Python 3.11.2, pandas 3.1.2, NumPy 2.4.6, Matplotlib 3.11.2, pytest 9.2.0, nbclient 0.11.0, and nbformat 5.11.1. The project `requirements.txt` was not changed.

From the repository root, install the existing project requirements and the test runner in your Python environment. `pytest` is not listed in the shared `requirements.txt`; it was installed only in the local test environment and is not a runtime dependency of the analytics module.

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
python -c "from src.analytics import run_analytics; run_analytics('data/processed', 'reports')"
```

Execute and save the notebook with `nbclient` using:

```python
from pathlib import Path
import nbformat
from nbclient import NotebookClient
path = Path("notebooks/03_exploratory_data_analysis.ipynb")
notebook = nbformat.read(path, as_version=4)
NotebookClient(
    notebook,
    timeout=900,
    kernel_name="python3",
    resources={"metadata": {"path": str(Path.cwd())}},
).execute()
nbformat.write(notebook, path)
```

## 10. Limitations and handoff

This is descriptive EDA. It does not estimate causal effects or guarantee business outcomes. It has no product IDs/product-level categories, geographic-region identifiers, inventory, stockout, cost, margin, or staffing data. No product or regional detail is inferred. Recorded Sales is reported in the source's supplied units; this analysis does not add a currency conversion, price adjustment, or inflation adjustment. Open-day and category means do not control for every operating or store-mix difference.

Only A2 deliverables are included: `src/analytics.py`, `tests/test_analytics.py`, `notebooks/03_exploratory_data_analysis.ipynb`, this report, the ten requested figure files, and optional derived summaries under `reports/analytics/`. Raw/processed data, A1/A3 source files, shared root files, and dependencies were not changed. The work remains on the assigned branch `arena/8261a6e0-retail-demand-sales-intelligen`, based on `parallel/business-analytics` at `66dceb3a4c8ffecf0bf68ea23a990cd858255642`; it is intended for independent review and has not been merged.
