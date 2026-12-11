# A1 — Data Engineering and SQL Handoff

Project: Retail Demand & Sales Intelligence Platform (DEPI Data Science & AI capstone)
Dataset: Rossmann Store Sales (Kaggle)
Scope: A1-CP01 data engineering checkpoint

## 1. Branch and baseline

- Execution branch (assigned by the environment, mapped from the task's
  `TARGET BRANCH: parallel/data-engineering`):
  `arena/aca2c9be-retail-demand-sales-intelligen`
- Baseline commit: `66dceb3a4c8ffecf0bf68ea23a990cd858255642`
- Baseline tree: `63305975281968b7fdacfd51333a5599f4766035`
- Task target branch `parallel/data-engineering` exists on the remote at the
  same baseline SHA `66dceb3a4c8ffecf0bf68ea23a990cd858255642`, so no
  divergence risk. No other branches (`main`, `parallel/business-analytics`,
  `parallel/machine-learning`, `central/integration`) were modified.
- This report is committed on the execution branch; the final commit SHA is
  recorded in the handoff message and PR body (a committed file cannot
  contain its own SHA).

## 2. Implemented functionality

New files (all inside the allowed write scope):

- `src/data_understanding.py` — `profile_data(raw_dir)` inspects the raw
  files without modifying them: shapes, column definitions, dtypes, missing
  values, duplicate rows, key uniqueness (`Store`, `(Store, Date)`, `Id`),
  date ranges, store coverage, train/test differences, and unusual-value
  findings. Also runnable as `python -m src.data_understanding --raw-dir data/raw`.
- `src/data_cleaning.py` — `clean_data(raw_dir, processed_dir)` reproduces
  the five processed files from `data/raw/` and validates schema, duplicate
  keys, merge row counts, and output completeness. Raw files are never
  modified. Runnable as
  `python -m src.data_cleaning --raw-dir data/raw --processed-dir data/processed`.
- `src/database.py` — `build_database(processed_dir, db_path)` creates a
  reproducible SQLite database (existing file is replaced) from the
  processed files and verifies row counts and foreign keys. Runnable as
  `python -m src.database --processed-dir data/processed --db-path database/retail.db`.
- `database/schema.sql` — readable SQLite schema (tables `stores`,
  `daily_sales`, `forecast_inputs`) plus lightweight indexes.
- `database/queries.sql` — 18 analytical queries (Q01–Q18) covering total
  sales, average sales (all-rows and open-only), sales by date/month/year,
  by store, by store type, by assortment, top/bottom stores, promo
  comparison, holiday comparisons, open vs closed days, seasonal patterns,
  and a forecast-inputs overview. KPI definitions are documented in the
  file header, including whether closed days are included.
- `tests/test_data_engineering.py` — profiling + cleaning tests on a small
  synthetic raw dataset (including every cleaning branch), raw-file
  immutability, repeatability, and rejection of duplicate keys / unknown
  stores.
- `tests/test_database.py` — SQLite build tests: tables, row counts,
  foreign-key integrity, SQL/Pandas KPI agreement, repeatable rebuild.
- `reports/A1_data_engineering.md` — this handoff.

Existing notebooks `01_data_understanding.ipynb` and
`02_data_cleaning.ipynb` were reviewed and found consistent with the
implementation and the committed processed files (a regenerated pipeline
run produced byte-identical output to all five tracked processed files),
so they were not modified. Notebooks 03 and 04 were not touched.
Shared root files (`requirements.txt`, `README.md`, `main.py`,
`MASTER_PLAN.md`, `CRITERIA_MATRIX.md`, `.gitignore`) were not modified.
No A2/A3 files were modified.

Importing any of the three modules has no side effects; all are importable
without running the workflow. Path arguments accept `str` or
`pathlib.Path`. No hard-coded machine paths; notebooks keep their existing
relative-path convention.

## 3. Cleaning decisions

Descriptive cleaning only; ML-specific imputation/encoding is A3's
responsibility and must be fitted on training data only.

1. `StateHoliday` is read as text (`'0'`, `'a'`, `'b'`, `'c'`) everywhere.
2. Store 815 `CompetitionOpenSinceYear == 1900` is implausible (all others
   are 1961–2015) and is treated as unknown (NaN → flag 0 → placeholder 0).
   No replacement year is invented.
3. `has_competition_info` = 1 iff both competition month and year were
   valid before filling; `has_promo2_info` = 1 iff all three Promo2 timing
   fields were present. Flags are computed before filling so placeholder
   zeros are never read as real values. (760 / 571 stores flagged 1.)
4. Missing `CompetitionDistance` (3 stores: 291, 622, 879) is filled with
   the median (2,325 m); the distribution is right-skewed (max 75,860 m).
5. Missing competition month/year and Promo2 week/year → 0 placeholders;
   missing `PromoInterval` → `'No Promo2'`. These are "unknown / not
   applicable" markers, not real dates, and are distinguished by the flags
   in (3).
6. Missing `Open` in test (11 rows, all Store 622) is filled from the
   store's own training history: the modal `Open` for that store on that
   `DayOfWeek`, with fallbacks to the store's overall mode then 1. The
   missing weekdays are Sat/Mon/Tue/Wed/Thu/Fri (2015-09-05, -07..-12,
   -14..-17); Store 622's historical open rate is ~0.94–1.00 on those
   weekdays (and exactly 0.0 on Sundays, which are absent from the
   missing set), so all 11 rows fill to 1. The fill is an estimate, not
   an observation.
7. No historical rows are removed. Closed days (172,817), open days with
   zero sales (54), and absent store-days (33,121) are all retained as-is.
   Absent store-days are NOT treated as closed days or zero sales, and no
   rows are invented.
8. Merge: left join on `Store` with `validate="many_to_one"`; row counts
   are asserted to be unchanged; `(Store, Date)` uniqueness is asserted;
   test never receives `Sales` or `Customers`; `Id` is retained in test /
   `forecast_inputs`. `Customers` remains historical-only.

## 4. Dataset shapes and columns

| File | Shape | Key columns |
|---|---|---|
| `data/processed/store_clean.csv` | 1,115 × 12 | `Store` unique |
| `data/processed/train_clean.csv` | 1,017,209 × 9 | `(Store, Date)` unique |
| `data/processed/test_clean.csv` | 41,088 × 8 | `Id` unique; `Sales`/`Customers` absent |
| `data/processed/train_merged.csv` | 1,017,209 × 20 | left-merge of the above |
| `data/processed/test_merged.csv` | 41,088 × 19 | keeps `Id` |

`data/processed/` outputs regenerated by the pipeline are byte-identical to
the previously committed processed files. Raw files are unchanged
(hash-verified before/after `clean_data` in tests).

## 5. Database tables and relationships

SQLite at `database/retail.db` (generated locally, NOT committed; ~133 MB):

- `stores` — primary key `Store`; one row per store (1,115).
- `daily_sales` — composite primary key `(Store, Date)`; foreign key
  `Store → stores.Store`; 1,017,209 rows; closed days retained.
- `forecast_inputs` — primary key `Id`; foreign key `Store → stores.Store`;
  `UNIQUE (Store, Date)`; 41,088 rows; no `Sales`/`Customers` columns.

Indexes: `daily_sales(Date)`, `daily_sales(Open)`, `daily_sales(Promo)`,
`daily_sales(StateHoliday)`, `daily_sales(SchoolHoliday)`,
`stores(StoreType)`, `stores(Assortment)`, `forecast_inputs(Date)`,
`forecast_inputs(Store)`.

`PRAGMA foreign_key_check` returns no violations; `PRAGMA integrity_check`
returns `ok`.

Products and geographic regions are not available in Rossmann and are
deliberately not modelled; documented here instead of invented.

## 6. Representative SQL results (from the built database)

Q01 Total sales: rows = 1,017,209; total sales = 5,873,180,623;
average per store-day (all rows, closed days included) = 5,773.82.
Open-day-only average = 6,955.51 (Q02).

Q06 Sales by StoreType (total / avg open-only):
a = 3,165,334,859 / 6,925.17; b = 159,231,395 / 10,231.41;
c = 783,221,426 / 6,932.51; d = 1,765,392,943 / 6,822.14.

Q07 Sales by Assortment (total / avg open-only):
a = 2,945,750,070 / 6,621.02; b = 70,946,312 / 8,639.35;
c = 2,856,484,241 / 7,300.53.

Q08 Top stores by total sales: 262 (19,516,842), 817 (17,057,867),
562 (16,927,322), 1114 (16,202,585), 251 (14,896,870) …
Q09 Bottom stores by total sales: 307 (2,114,322), 543 (2,179,287),
198 (2,268,273), 208 (2,302,052), 263 (2,306,075) …

Q10 Promo comparison (avg open-only): Promo 0 → 5,929.41;
Promo 1 → 8,228.28 (total sales 2.77B vs 3.10B).
Q11 StateHoliday (avg open-only): 0 → 6,953.52; a → 8,487.47;
b → 9,887.89; c → 9,743.75.
Q12 SchoolHoliday (avg open-only): 0 → 6,896.78; 1 → 7,200.18.

Q13 Open vs closed: Open=0 → 172,817 rows, Sales = 0; Open=1 →
844,392 rows, total 5,873,180,623, 54 zero-sales rows.
Q14 DayOfWeek (avg open-only / open rate): Mon 8,216.07 / 0.950;
Tue 7,088.11 / 0.988; Wed 6,728.12 / 0.974; Thu 6,767.31 / 0.923;
Fri 7,072.68 / 0.951; Sat 5,874.84 / 0.995; Sun 8,224.72 / 0.025.
Q15 Month-of-year: December strongest (8,608.96 avg open-only),
August weakest (6,648.98).
Q16 Year (avg open-only): 2013 → 6,814.39; 2014 → 7,025.40;
2015 → 7,088.13.
Q04 year-month covers 31 months (2013-01 .. 2015-07); Q03 by date covers
942 dates; Q17 forecast inputs: 41,088 rows, 856 stores,
2015-08-01..2015-09-17, 35,104 open rows, 16,264 promo rows; Q18 shows
48 future dates. All 18 queries execute cleanly against the built
database.

SQL/Pandas agreement verified on: total sales (5,873,180,623 both),
average sales all-rows and open-only, sales by StoreType, by Assortment,
by Promo (open-only), by StateHoliday (open-only), top/bottom store, and
open/closed counts. See `tests/test_database.py`.

## 7. Unusual values worth Central Engineering's attention

- 54 open rows with Sales = 0 across 41 stores (2 with Customers > 0:
  Store 1100 on 2014-04-29 with 3 customers; Store 948 on 2013-04-25 with
  5 customers). Kept, flagged for A3 review.
- All `Open == 0` rows have Sales = 0 and Customers = 0 (172,817 rows).
- 33,121 absent (store, date) pairs in train (180 stores missing the whole
  2014-07-01..2014-12-31 half-year, plus Store 988 missing 2013-01-01).
  Not imputed; do not treat as zeros.
- Test `Open` missing for 11 rows of Store 622 (Ids 480, 1336, 2192,
  3048, 4760, 5616, 6472, 7328, 8184, 9040, 10752;
  2015-09-05..2015-09-17, weekdays Sat/Mon/Tue/Wed/Thu/Fri only — no
  Sundays). Store 622's historical Sunday open rate is 0.0 but open rate
  is ~0.94–1.00 on every other weekday, so the weekday-mode fill yields
  1 for all 11 rows. Treat as imputed, not observed.
- DayOfWeek agrees with the calendar for every row in train and test
  (0 mismatches). Train and test have zero date overlap. All test stores
  exist in `store.csv` and in train's store set. Sample submission Ids
  match test exactly (41,088 Ids, 0 duplicates).

## 8. Tests and exact results

Command: `python -m pytest tests/ -v`

Result: **9 passed in 0.47s** (Python 3.11.2, pytest 9.2.0, pandas 3.1.2,
numpy 2.5.5, SQLite 3.40.1). Note: the sandbox does not have the pinned
`requirements.txt` environment preinstalled (system pandas is absent); tests
were run in a local venv with pandas 3.1.2. No dependency changes are
required — `pandas`, `numpy`, `sqlite3` (stdlib), and `pytest` (test-only)
are sufficient. Per instructions, `requirements.txt` was not modified; if
Central Engineering wants `pytest` pinned in the shared environment, that
is a shared-file change to be made by them.

## 9. Commands to reproduce

```bash
# from the repository root
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # pandas, numpy, matplotlib, ...
pip install pytest                # test-only dependency

python -m src.data_understanding --raw-dir data/raw
python -m src.data_cleaning --raw-dir data/raw --processed-dir data/processed
python -m src.database --processed-dir data/processed --db-path database/retail.db
python -m pytest tests/ -v
sqlite3 database/retail.db < database/queries.sql   # optional: run all KPIs
```

Module-level API (for A2/A3 and Central Engineering):

```python
from src.data_understanding import profile_data
from src.data_cleaning import clean_data
from src.database import build_database

profile = profile_data("data/raw")
outputs = clean_data("data/raw", "data/processed")   # dict of paths + shapes
info = build_database("data/processed", "database/retail.db")
```

## 10. Known limitations / unfinished items

- 11 test `Open` values for Store 622 are filled (estimate), not observed;
  downstream consumers should treat them as imputed.
- 33,121 absent train (store, date) pairs are missing data, not closed
  days; absence analysis is descriptive only.
- 54 open zero-sales rows and the 1900 competition year are documented but
  require no row removal; A3 should decide modeling treatment.
- Products/regions do not exist in Rossmann; no product or region columns
  or queries were invented.
- `database/retail.db` must be generated locally; it is not committed.
- Notebooks 01/02 already agreed with the implementation and the
  committed processed files, so no notebook edits were needed; notebooks
  03/04 (A2/A3-adjacent material) were not touched.
- No shared-file changes are required for this checkpoint. If acceptance
  criteria demand pinned `pytest`, that is a Central Engineering/owner
  decision on `requirements.txt`.
- KPI averages include closed rows by default and are labelled as such;
  open-only averages are computed alongside in every query and report.

## 11. Pull request

Draft PR `arena/aca2c9be-retail-demand-sales-intelligen` → `central/integration`:
see handoff message / PR body for the final URL. Not merged, per
instructions. Stopping after publication for Central Engineering review.
