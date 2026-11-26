# Phase 1: Data Collection & Understanding

**Project:** Retail Demand & Sales Intelligence Platform
**Dataset:** Rossmann Store Sales (Kaggle)
**Phase status:** Complete as an inspection phase. No data was cleaned, filtered, or modified.

### Labels used in this report

| Label | Meaning |
|---|---|
| **Confirmed** | Directly visible in an output from our inspection notebook |
| **Suspected** | Looks unusual, but the cause is not known |
| **Pending** | Not yet investigated (or not verified by any output) |
| **Official description** | Taken from Kaggle's dataset description, not measured by us |

> **Important:** The "Official description" entries were written from general knowledge of the Kaggle data description. They were **not** compared against the Kaggle page during this work. Please check them against the Data tab before using this report as a final reference.

---

## 1. Phase Overview and Objectives

### 1.1 Purpose

Phase 1 answers one question: **what does the raw data actually contain?** Cleaning or modeling data we do not understand leads to wrong results, so this phase builds that understanding first.

### 1.2 Scope

- **Inspection only.** No rows were removed and no missing values were filled.
- **Raw files untouched.** The four CSV files in `data/raw/` were only read. The `Date` conversion to a date type was done in memory in the notebook and was not saved to any file.
- **No cleaning was applied in this phase.** Only two preliminary decisions were recorded about competition years: Store 815's year of 1900 is **agreed in principle** to be set to missing in Phase 2, **only after** the step is shown and approved; Store 146's year of 1961 is **kept as is** and documented as unusual but unverified. All other ideas that came up are listed in Section 7 as questions to investigate, not as approved actions.

### 1.3 Objectives

1. Confirm that all four files load correctly.
2. Understand the structure of each file: shape, columns, data types.
3. Identify the target variable and the columns that are not available at prediction time.
4. Document missing values and unusual values.
5. Establish the time range and store coverage of the training and test data.
6. Record the questions that Phase 2 must investigate.

### 1.4 Work performed

| Step | What was checked | Result type |
|---|---|---|
| Loading | Files exist; shapes and column names | Confirmed |
| Raw rows and types | First rows, data types, missing values, unique counts | Confirmed |
| Categorical columns | Value counts for holiday, promo, day, store type, assortment columns | Confirmed |
| Time and coverage | Date ranges, store coverage, rows per store | Confirmed |
| Leakage check | Columns present in only one of train / test | Confirmed |
| `Open` vs `Sales` | Sales on closed days; open days with zero sales; negative sales | Confirmed |
| Missing `Open` in test | Which rows, stores, and dates are affected | Confirmed |
| Store 622 history | Open rate by weekday in train | Confirmed |
| `store.csv` missing values | Promo2 and competition columns | Confirmed |
| Competition years | Year distribution; years before 2000; Store 815 details | Confirmed |
| Value ranges | Valid values of competition month, Promo2 week and year | Confirmed |
| Final verification: duplicates | Fully duplicated rows in train, store, test; duplicate (Store, Date) pairs in train | Confirmed |
| Final verification: merge | Left merge of train with store, with indicator | Confirmed |
| Final verification: submission file | Columns, types, first rows, `Id` match with test | Confirmed |

The checks were run in the notebook `notebooks/01_data_understanding.ipynb`. The three final verification checks were run afterwards, as separate cells, and nothing was saved or modified.

### 1.5 Environment (as reported by the author)

- Python 3.12.0 in a virtual environment at `D:\DEPI\GP\venv`
- pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, Jupyter, IPykernel
- Visual Studio Code, with a Jupyter kernel named "Python 3.12 (Retail Demand Platform)"

### 1.6 What Phase 1 did not cover

These are gaps in the inspection, not findings.

- **Merge of `test` with `store`:** not run. Only the `train` + `store` merge was verified (Section 5.2). Every test store exists in train and in `store.csv`, which implies a clean match, but this is an inference.
- **Duplicate (Store, Date) pairs in `test`:** not checked directly. The row count (41,088) equals 856 stores x 48 dates, which suggests one row per store-day.
- **Visualizations: none.** Only summary statistics were used. No distribution has been plotted.
- **Relationships between columns: not measured.** No correlation was computed.

**Resolved in the final verification** (details in Sections 2.7, 4.3, and 5.2):
- No fully duplicated rows in train, store, or test, and no duplicate (Store, Date) pairs in train.
- The `train` + `store` left merge keeps all 1,017,209 rows with 0 unmatched rows.
- `sample_submission.csv` has the columns `Id` and `Sales`.

---

## 2. Dataset Source and Description of the Four Files

### 2.1 Source

- **Dataset:** Rossmann Store Sales, a Kaggle competition.
- **Link:** https://www.kaggle.com/competitions/rossmann-store-sales/data
- **Verification note:** this link comes from the project brief. It was **not independently opened or verified** during this work.
- **Acquisition:** the files were downloaded manually from Kaggle and placed in `data/raw/`. No API was used.

### 2.2 Two kinds of information in this report

| Kind | Where it comes from | Example |
|---|---|---|
| **Official description** | Kaggle's data description | "`Promo2` is a continuing promotion for some stores" |
| **Observed** | Outputs from our inspection | "571 stores have `Promo2 = 1`" |

The official description says what a column is meant to represent. Our observations show what the file contains. The two can disagree, which is why they are kept separate.

### 2.3 The four files

| File | Role | Rows x Columns (observed) |
|---|---|---|
| `train.csv` | Historical daily records per store, including the target `Sales` | 1,017,209 x 9 |
| `store.csv` | One row per store with static information | 1,115 x 10 |
| `test.csv` | Rows for which sales must be predicted | 41,088 x 8 |
| `sample_submission.csv` | Template for the prediction file format | 41,088 x 2 |

**How the files connect (official description):** `train.csv` and `test.csv` link to `store.csv` through the `Store` column.

### 2.4 `train.csv` columns

| Column | Official meaning | Observed in our inspection |
|---|---|---|
| `Store` | Unique store ID | 1,115 distinct stores |
| `DayOfWeek` | Day of the week as a number | Values 1 to 7. The mapping 1 = Monday ... 7 = Sunday is a convention; it was not verified. |
| `Date` | Calendar date | Stored as text; 942 distinct dates |
| `Sales` | Turnover of the store on that day (**target**) | Integer; min 0, max 41,551 |
| `Customers` | Number of customers on that day | Integer; present in train only |
| `Open` | Whether the store was open (0 = closed, 1 = open) | 844,392 open rows; 172,817 closed rows |
| `Promo` | Whether the store ran a promotion that day | 388,080 promo rows; 629,129 non-promo rows |
| `StateHoliday` | `a` = public holiday, `b` = Easter, `c` = Christmas, `0` = none | Text values `0` (986,159), `a` (20,260), `b` (6,690), `c` (4,100) |
| `SchoolHoliday` | Whether the store was affected by school closures | 181,721 rows with 1; 835,488 rows with 0 |

### 2.5 `store.csv` columns

| Column | Official meaning | Observed in our inspection |
|---|---|---|
| `Store` | Unique store ID | 1,115 rows, one per store |
| `StoreType` | One of four store models: `a`, `b`, `c`, `d` | `a`: 602, `b`: 17, `c`: 148, `d`: 348 |
| `Assortment` | `a` = basic, `b` = extra, `c` = extended | `a`: 593, `b`: 9, `c`: 513 |
| `CompetitionDistance` | Distance to the nearest competitor store (meters, per the official description) | 3 missing; min 20, median 2,325, max 75,860 |
| `CompetitionOpenSinceMonth` | Approximate month the nearest competitor opened | 354 missing; values 1 to 12 |
| `CompetitionOpenSinceYear` | Approximate year the nearest competitor opened | 354 missing; range 1900 to 2015 |
| `Promo2` | Whether the store takes part in a continuing promotion (0 = no, 1 = yes) | 544 stores with 0; 571 stores with 1 |
| `Promo2SinceWeek` | Calendar week when the store started Promo2 | 544 missing; 24 distinct values, all between 1 and 50 |
| `Promo2SinceYear` | Year when the store started Promo2 | 544 missing; values 2009 to 2015 |
| `PromoInterval` | Months in which Promo2 starts anew | 544 missing; `Jan,Apr,Jul,Oct` (335), `Feb,May,Aug,Nov` (130), `Mar,Jun,Sept,Dec` (106) |

### 2.6 `test.csv` columns

| Column | Official meaning | Observed in our inspection |
|---|---|---|
| `Id` | Row identifier for the submission file | 41,088 distinct values; exists in test only |
| `Store` | Store ID | 856 distinct stores |
| `DayOfWeek`, `Promo`, `SchoolHoliday` | Same meaning as in `train.csv` | Present, no missing values |
| `Date` | Calendar date | Stored as text; 48 distinct dates |
| `Open` | Whether the store is open | 35,093 open; 5,984 closed; **11 missing** |
| `StateHoliday` | Same meaning as in `train.csv` | Only `0` (40,908) and `a` (180) appear |

`test.csv` contains no `Sales` and no `Customers` column (see Section 6.2).

### 2.7 `sample_submission.csv`

- **Confirmed:** 41,088 rows and 2 columns, named `Id` and `Sales`, both integer type.
- **Confirmed:** every `Sales` value is 0, so the values are **placeholders** and must never be used for training or evaluation.
- **Confirmed:** its `Id` column is identical to the `Id` column of `test.csv`, in the same order, with no duplicate values. Each test row has exactly one slot in the submission.
- **Role:** a format template only. The final prediction file will contain `Id` and a predicted `Sales` for each test row.

---

## 3. Dataset Structure

### 3.1 Shapes and data types

| File | Shape | Notes (Confirmed) |
|---|---|---|
| `train` | 1,017,209 x 9 | `Date` and `StateHoliday` are text; all other columns are integers |
| `store` | 1,115 x 10 | `StoreType`, `Assortment`, `PromoInterval` are text; competition and Promo2 date columns are floats because they contain missing values |
| `test` | 41,088 x 8 | `Date` and `StateHoliday` are text; `Open` is a float because of its 11 missing values (in train it is an integer) |
| `sample_submission` | 41,088 x 2 | Columns `Id` and `Sales`, both integers; `Sales` is all 0 (placeholder) |

**Why this matters:** `Date` must become a real date type before we can sort or split by time. `StateHoliday` stores "no holiday" as the text `0`, so it is a category, not a number. Month and year columns stored as floats are a consequence of missing values, not evidence of decimals.

*Note:* the notebook displayed text columns with the type name `str`. This is how the installed pandas version labels them.

### 3.2 Column lists

- **train:** `Store`, `DayOfWeek`, `Date`, `Sales`, `Customers`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`
- **store:** `Store`, `StoreType`, `Assortment`, `CompetitionDistance`, `CompetitionOpenSinceMonth`, `CompetitionOpenSinceYear`, `Promo2`, `Promo2SinceWeek`, `Promo2SinceYear`, `PromoInterval`
- **test:** `Id`, `Store`, `DayOfWeek`, `Date`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`

### 3.3 Target variable and column availability

**Target (Confirmed):** `Sales`, present in `train` only.

| Check | Result (Confirmed) |
|---|---|
| In train but not in test | `Sales`, `Customers` |
| In test but not in train | `Id` |

- `Sales` is what we predict.
- `Customers` exists only in train, so it cannot be an input feature (Section 6.2).
- `Id` is only a row label for the submission file and carries no information about demand.

---

## 4. Data Quality Assessment

### 4.1 Missing values

**train:** no missing values in any column. **Confirmed.** This does not mean the data is clean; Section 4.2 lists unusual values.

**store:**

| Column(s) | Missing | Share | Status |
|---|---|---|---|
| `CompetitionDistance` | 3 | 0.27% | Confirmed |
| `CompetitionOpenSinceMonth`, `CompetitionOpenSinceYear` | 354 each | 31.75% | Confirmed |
| `Promo2SinceWeek`, `Promo2SinceYear`, `PromoInterval` | 544 each | 48.79% | Confirmed |

**test:** only `Open` has missing values: 11 rows (0.03%). **Confirmed.**

**What we verified about the patterns:**

- **Promo2 columns (Confirmed):** all 544 stores with `Promo2 = 0` have all three Promo2 columns empty, and none of the 571 stores with `Promo2 = 1` has any gap. So the gaps follow the `Promo2` flag exactly: they appear where the store does not take part in Promo2. This is a *structural* pattern, not random data loss. *What we do not know:* how to represent it for modeling. That is a Phase 2 question.
- **Competition date (Confirmed):** the month and year are missing together for all 354 stores. Of these, 351 have a known `CompetitionDistance` and 3 do not. *Suspected but unverified:* these may be stores whose competitor opening date is simply unknown. The data does not say why.
- **`CompetitionDistance` (Confirmed):** the 3 stores are 291, 622, and 879. All three also lack the competition month and year.
- **Test `Open` (Confirmed):** all 11 missing rows belong to **Store 622**. See Section 6.5.

### 4.2 Unusual values

| Observation | Evidence (Confirmed) | Status |
|---|---|---|
| Open days with zero sales | 54 rows, 41 stores, dates 2013-01-17 to 2015-05-15; no store has more than 3 rows (Store 28 has 3). | Cause **unknown** |
| Customers on those 54 rows | mean 0.15, max 5; most are 0. One row (Store 948, 2013-04-25) has 5 customers with 0 sales. | Cause **unknown** |
| Competition year 1900 | Store 815 only. Its other fields look ordinary (StoreType `a`, Assortment `a`, distance 590, month 1). | **Suspected** invalid |
| Competition year 1961 | Store 146 only. Its other fields look ordinary (distance 8,050, month 10). | **Suspected**, unverified; kept as is by decision |
| `Sept` spelling | `PromoInterval` writes September as `Sept`, not `Sep` | Confirmed; matters for any later month parsing |

**Competition years (Confirmed):** 20 stores have a year before 2000. Eighteen of them fall between 1990 and 1999. The next-oldest year after 1961 is 1990 (5 stores), a gap of about 29 years. From 2000 onward every year has stores (10 to 83 per year). 2015 has 38 stores.

### 4.3 Other observations

| Observation | Evidence | Status |
|---|---|---|
| No negative sales | 0 rows with `Sales < 0` | Confirmed |
| No duplicate rows | 0 fully duplicated rows in train, store, and test; 0 duplicate (Store, Date) pairs in train | Confirmed |
| `StateHoliday` has no duplicate forms | Values are `0`, `a`, `b`, `c`; `0` appears once, as text | Confirmed |
| Large maximum sales | Open-day sales: mean 6,955.5, median 6,369, 75th percentile 8,360, max 41,551 | Confirmed values; **not investigated** whether extremes are errors or real |
| `CompetitionDistance` statistics | count 1,112; mean 5,404.9; std 7,663.2; min 20; 25% 717.5; median 2,325; 75% 6,882.5; max 75,860 | Confirmed statistics |
| Shape of the `CompetitionDistance` distribution | The mean is above the median, and the max is far above the 75th percentile. | **Pending Verification:** no histogram has been drawn, so we do not label it "skewed" yet |
| Small category groups | StoreType `b`: 17 stores; Assortment `b`: 9 stores | Confirmed counts; conclusions about these groups will rest on few stores |
| Valid ranges | Competition month: 1 to 12. Promo2 week: 24 distinct values, all 1 to 50. Promo2 year: 2009 to 2015. | Confirmed |
| Rows per weekday | Days 4 and 5: 145,845 each; day 3: 145,665; day 2: 145,664; days 1, 6, 7: 144,730 each | Confirmed; no action implied |
| File row order | In `train` and `test`, the first rows shown are the newest dates | Observed from the first rows only; we do not rely on file order |

---

## 5. Temporal and Store Coverage

### 5.1 Date ranges (Confirmed)

| File | First date | Last date | Distinct dates |
|---|---|---|---|
| train | 2013-01-01 | 2015-07-31 | 942 |
| test | 2015-08-01 | 2015-09-17 | 48 |

- Test begins **1 day after** train ends. There is no missing time between them.
- 856 test stores x 48 days = 41,088, which equals the number of test rows.

> **Correction made during inspection:** an early review wrongly described a gap between train and test. This was based on the first rows of `test.csv`, which show the newest dates because the file appears to be sorted newest to oldest. The verified dates above are correct.

### 5.2 Store coverage (Confirmed)

| Check | Result |
|---|---|
| Stores in train | 1,115 |
| Stores in test | 856 |
| Stores in `store.csv` | 1,115 |
| Test stores missing from train | 0 |
| Train stores missing from `store.csv` | 0 |

**Meaning:** every store we must predict has history in train, so no brand-new store needs predicting. Every train store has a matching row in `store.csv`, so a join should match all rows. The join was then run as a final verification check (below).

**Merge validation (Confirmed, `train` + `store`, left merge with indicator):**

| Check | Result |
|---|---|
| Train rows | 1,017,209 |
| Merged rows | 1,017,209 (unchanged) |
| Rows matched (`both`) | 1,017,209 |
| Rows with no matching store (`left_only`) | 0 |
| Duplicate (Store, Date) pairs after merge | 0 |

The merged table had 19 columns including the temporary `_merge` helper (18 without it). It was a temporary in-memory check and was not saved. The `test` + `store` merge was not run.

### 5.3 Missing store-day combinations (Pending)

| Quantity | Value |
|---|---|
| Possible store-days (1,115 stores x 942 dates) | 1,050,330 |
| Rows in train | 1,017,209 |
| Difference | **33,121** |
| Rows per store (min / max) | 758 / 942 |
| Stores with fewer than 942 rows | 181 |

**How to read this carefully:**

- The arithmetic is confirmed. The *explanation* is not.
- An absent row is **not automatically an error.** The data may simply contain no record for a store on some days (for example, a store that was not operating or not reporting). We do not yet know which.
- We have not looked at which stores or which dates are absent, whether the absences form continuous blocks, or whether they are related to closures. Phase 2 will investigate, and the result may or may not lead to any action.
- The 54 zero-sales days and these absent days are separate observations. We have not linked them.
- **Confirmed:** the absent store-days are not caused by duplicates. The duplicate check found none, and duplicates could only add rows. The reason for the absence remains unknown.

---

## 6. Key Findings and Insights

### 6.1 Closed days always have zero sales (Confirmed)

All 172,817 closed rows have `Sales = 0`: min, max, and mean are all 0, and no closed day has sales above 0. About 17% of train rows (172,817 of 1,017,209) are closed days. **Why it matters:** `Open = 0` fully determines `Sales = 0`, so closed days carry no information about demand levels. How to treat them in modeling is a Phase 2 question.

### 6.2 Why `Customers` must not be a prediction feature

> **`Customers` is present in `train.csv` but absent from `test.csv` (Confirmed).** Two reasons it cannot be used:
>
> 1. **Availability (Confirmed):** when we forecast future dates, the number of customers for those dates does not exist yet. A model trained with `Customers` could not be given that input at prediction time.
> 2. **Information from the future (reasoning, not measured):** the number of customers is only known after the day has happened, and it is very likely closely related to `Sales`. Using it would hand the model information that is not available when a real forecast is made. This is called *data leakage*. We did **not** compute a correlation between `Customers` and `Sales`, so the strength of this relationship is **Pending Verification**. The first reason alone is enough to exclude the column.

### 6.3 The test set is a future time window (Confirmed)

Test covers the 48 days after the training period ends. **Recommendation (not a final decision):** because the task is to predict the future from the past, model validation should be **chronological**: train on earlier dates and evaluate on later ones, not on a random split. A random split would let the model see future dates while learning, which gives unrealistically good results. The exact validation split (for example, the length of the held-out period) is **not decided** and will be chosen during modeling preparation.

### 6.4 Missing Promo2 fields follow the Promo2 flag (Confirmed)

The three Promo2 columns are empty exactly for the 544 stores with `Promo2 = 0`. They are empty because the information does not apply to those stores, not because values were lost. **Why it matters:** treating them as ordinary "missing data" could be misleading. How to encode them is **pending**.

### 6.5 Store 622

- **Confirmed (train):** Store 622 has 942 rows (the full period). Its share of open days by `DayOfWeek` is 0.000 for day 7, 1.000 for day 6, and between 0.941 and 0.993 for days 1 to 5.
- **Confirmed (test):** all 11 missing `Open` values belong to Store 622. They fall on 11 dates between 2015-09-05 and 2015-09-17, and the `DayOfWeek` values in those rows are 1 to 6 (none are 7).
- **Interpretation (convention, not verified):** if `DayOfWeek` 7 means Sunday, then in train this store never opened on that weekday and was open on nearly all other days. We have not checked what the store's closed days in train look like beyond these weekday shares.
- **Also confirmed:** Store 622 is one of the 3 stores with missing `CompetitionDistance`.
- **Pending:** how to treat the 11 missing values. The weekday history is evidence to weigh, not a decision.

### 6.6 Small store-type and assortment groups (Confirmed counts)

StoreType `b` has 17 stores and Assortment `b` has 9. Any comparison involving these groups will rest on very few stores and should be interpreted cautiously.

### 6.7 Competition years: mostly plausible, two isolated values (Confirmed)

Years from 1990 onward form a continuous run, while 1900 (Store 815) and 1961 (Store 146) stand apart. Nothing in the data confirms or explains either value. Decisions on them are in Appendix A.

---

## 7. Potential Issues to Investigate in Phase 2

These are questions to answer, not approved actions. Any idea mentioned is an **option to evaluate**.

| # | Issue | Evidence | What we do not know | Question to answer |
|---|---|---|---|---|
| 1 | Missing store-days | 33,121 fewer rows than 1,115 x 942; 181 stores below 942 rows (min 758) | Which stores and dates; why absent; whether related to closures | Which store-days are absent and do they form a pattern? |
| 2 | Open days with zero sales | 54 rows, 41 stores, 2013-01-17 to 2015-05-15 | The cause | Are these recording problems or real? Should they be kept? (Option: exclude from training) |
| 3 | Missing `Open` in test | 11 rows, all Store 622 | Whether the store was open on those dates | What value, if any, is justified? (Option: use the store's weekday history) |
| 4 | Missing `CompetitionDistance` | Stores 291, 622, 879 | The true distances | How should these 3 values be handled and justified? (Option: median fill) |
| 5 | Missing competition date | 354 stores, month and year missing together | Why missing | How should "unknown" be represented? (Option: keep missing plus an indicator) |
| 6 | Promo2 columns | Empty for exactly the 544 non-participants | Best encoding | How to represent "not participating"? (Option: a "None" category for `PromoInterval`) |
| 7 | Competition year 1900 | Store 815 | The true year | Agreed in principle to set to missing; to be applied only after step-by-step review |
| 8 | Competition year 1961 | Store 146 | Whether valid | Kept as is and documented as unusual but unverified |
| 9 | `Date` as text | Both train and test | None | Convert to a date type and save only to `data/processed/` |
| 10 | Closed days | 172,817 rows, all `Sales = 0` | Best modeling treatment | How should closed days be handled? (Option: train on open days only) |
| 11 | Merge test | **Resolved:** `train` + `store` kept 1,017,209 rows, 0 unmatched | `test` + `store` merge not run | Confirm the `test` merge when the processed test file is built |
| 12 | Duplicate rows | **Resolved:** none in train, store, test; no duplicate (Store, Date) in train | (Store, Date) in `test` not directly checked | None for train; optional check for test |
| 13 | `sample_submission.csv` columns | **Resolved:** `Id` and `Sales`; `Id` matches test exactly; `Sales` all 0 | None | None; placeholders must not be used for training |
| 14 | Very large sales values | Max 41,551 vs 75th percentile 8,360 | Whether errors or real | Are extreme values valid? (Likely examined in EDA) |
| 15 | `Sept` spelling | In `PromoInterval` | None | Handle if months are converted to numbers |
| 16 | `CompetitionDistance` distribution | Mean above median | Its actual shape | Plot a histogram before describing it |

---

## Appendix A: Decision Log

### Decisions made

| Item | Decision |
|---|---|
| Phase 1 | Complete **as an inspection phase**. This does not approve any cleaning action. |
| Store 815 (year 1900) | Agreed in principle to set to missing in Phase 2, after the step is shown and approved |
| Store 146 (year 1961) | **Keep as is.** Document as unusual but unverified. Change only if further evidence appears. |
| Git: repository | Use the team's existing repository (`https://github.com/Salma752/depi-project`), cloned at `D:\DEPI\depi-project`. No separate repository will be created. |
| Git: working copy | The working project stays in `D:\DEPI\GP`. The two folders stay separate. |
| Git: contribution | Use a separate feature branch, never push directly to `main`. Copy only reviewed deliverables later. |
| Git: status | No files have been moved, copied, committed, or pushed. |
| Final verification | Three checks completed (duplicates, merge, submission file). No data was changed or saved. |

### Not yet decided

| Item | Status |
|---|---|
| All other cleaning ideas in Section 7 | Proposed only, not approved |
| Exact chronological validation split | Not decided; to be chosen during modeling preparation |
| Treatment of closed days | Not decided |
| Treatment of the 54 zero-sales open days | Not decided |
| Treatment of the 11 missing test `Open` values | Not decided |
| Treatment of missing `CompetitionDistance` | Not decided |

### Pending verification

- Kaggle link and "Official description" entries not compared with the Kaggle page
- `test` + `store` merge, and (Store, Date) duplicates in `test`
- Correlation between `Customers` and `Sales`
- Shape of the `CompetitionDistance` distribution
- Meaning of `DayOfWeek` numbers (1 = Monday ... 7 = Sunday is a convention)
- Cause and pattern of the 33,121 absent store-days

Phase 2 has not started.