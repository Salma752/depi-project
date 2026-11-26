# Phase 2: Data Cleaning and Preprocessing Log

## 1. Overview

This phase focused on cleaning and preparing the Rossmann Store Sales datasets while preserving the original raw data.

The following datasets were processed:
- `train.csv`
- `store.csv`
- `test.csv`

All preprocessing operations were performed on working copies. The original raw files were not modified.

## 2. Data Integrity and Initial Checks

Before preprocessing, the datasets were inspected for:
- Missing values.
- Duplicate records.
- Data types.
- Invalid or suspicious values.
- Store and date consistency.
- Relationships between missing values and business indicators.

The original dataset dimensions were:

| Dataset | Rows | Columns |
|---|---:|---:|
| Train | 1,017,209 | 9 |
| Store | 1,115 | 10 |
| Test | 41,088 | 8 |

## 3. Cleaning Decisions and Actions

### 3.1 Competition Information

**CompetitionDistance**

- Three missing values were identified.
- The missing values were replaced using the median of the available `CompetitionDistance` values.
- The calculated median was 2,325 meters.
- No missing-value indicator column was added.

**CompetitionOpenSinceMonth and CompetitionOpenSinceYear**

- Missing values were replaced with `0`.
- Zero represents an unknown competition opening date, not an actual month or year.
- Store 815 had an invalid-looking competition opening year of 1900. This value was converted to missing before applying the replacement strategy.
- Store 146's year (1961) was retained because there was insufficient evidence to classify it as invalid.

### 3.2 Promo2 Information

Investigation confirmed that all 544 stores with `Promo2 = 0` had missing values in:
- `Promo2SinceWeek`
- `Promo2SinceYear`
- `PromoInterval`

All missing values in these columns were treated as structurally not applicable because these stores do not participate in Promo2.

The following replacements were applied:

| Column | Replacement |
|---|---|
| `Promo2SinceWeek` | 0 |
| `Promo2SinceYear` | 0 |
| `PromoInterval` | `No Promo2` |

All 571 stores with `Promo2 = 1` already had complete information in these columns.

### 3.3 Missing Test Open Values

- Eleven missing `Open` values were identified in the test dataset.
- All eleven records belonged to Store 622.
- The missing dates were between September 5 and September 17, 2015.

Historical opening patterns for Store 622 were examined by day of the week.

The historical opening rates were:

| Day of Week | Historical Opening Rate |
|---|---:|
| Monday | 95.52% |
| Tuesday | 99.26% |
| Wednesday | 97.78% |
| Thursday | 94.07% |
| Friday | 95.56% |
| Saturday | 100.00% |
| Sunday | 0.00% |

The most frequent historical `Open` value (mode) for each corresponding weekday was used to estimate the missing values.

All eleven missing values were estimated as `Open = 1`.

**Important:** These values are historical estimates, not confirmed original observations. This assumption should be considered when interpreting model predictions.

### 3.4 Sales, Customers, and Store-Day Records

- No rows were deleted.
- Closed days were retained.
- Open days with zero sales were retained.
- Sales and Customers values were not modified.
- Missing store-day records were not artificially created.

## 4. Data Type Standardization

The following standardization was performed:

- `Date` was converted to datetime in Train and Test.
- `StateHoliday` was converted to pandas string dtype.
- The original categorical values were preserved.

No arbitrary categorical relabeling or encoding was performed during this phase.

## 5. Dataset Merging

The cleaned Store dataset was merged with Train and Test using `Store` as the key.

A left join was used with a many-to-one validation relationship.

Final merged dimensions:

| Dataset | Rows | Columns |
|---|---:|---:|
| Train Merged | 1,017,209 | 18 |
| Test Merged | 41,088 | 17 |

All Train and Test records matched a Store record.

The `Customers` column remains in Train because it is available in the historical training data. It is not available in Test and must not be used as a model input feature.

## 6. Final Validation

The saved processed datasets were reloaded and validated.

### 6.1 Missing Values

| Dataset | Total Missing Values |
|---|---:|
| Train Merged | 0 |
| Store Clean | 0 |
| Test Merged | 0 |

### 6.2 Duplicate Records

| Check | Result |
|---|---:|
| Train full duplicates | 0 |
| Store full duplicates | 0 |
| Test full duplicates | 0 |
| Train Store-Date duplicates | 0 |
| Test Store-Date duplicates | 0 |

### 6.3 Store Matching

| Dataset | Unmatched Rows |
|---|---:|
| Train Merged | 0 |
| Test Merged | 0 |

### 6.4 Date Validation

| Dataset | Date Range |
|---|---|
| Train | 2013-01-01 to 2015-07-31 |
| Test | 2015-08-01 to 2015-09-17 |

The Date column was successfully reloaded as datetime in both datasets.

### 6.5 Row Count Preservation

| Dataset | Original Rows | Final Rows |
|---|---:|---:|
| Train | 1,017,209 | 1,017,209 |
| Store | 1,115 | 1,115 |
| Test | 41,088 | 41,088 |

No records were added or removed.

## 7. Final Processed Files

The following files were saved in `data/processed/`:

- `train_clean.csv`
- `store_clean.csv`
- `test_clean.csv`
- `train_merged.csv`
- `test_merged.csv`

The original raw datasets remain unchanged.

## 8. Important Notes for the Next Project Phases

1. `Customers` must be excluded from prediction features because it is unavailable in the original test dataset.
2. Zero values in `CompetitionOpenSinceMonth` and `CompetitionOpenSinceYear` represent unknown dates and must not be treated as real calendar values during feature engineering.
3. Zero values in `Promo2SinceWeek` and `Promo2SinceYear`, together with `No Promo2`, represent stores that do not participate in Promo2.
4. The eleven missing Test `Open` values were estimated using historical weekday patterns and should be documented as estimates.
5. Future model evaluation must use chronological validation to avoid data leakage.

## 9. Conclusion

Phase 2 successfully completed the cleaning, preprocessing, and merging of the Rossmann datasets.

All final processed datasets passed the validation checks for missing values, duplicate records, store matching, date consistency, and row count preservation.

The processed datasets are ready for the next project phase, subject to the documented assumptions and modeling considerations.