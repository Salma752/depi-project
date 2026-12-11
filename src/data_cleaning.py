"""Reproducible cleaning and merging for the Rossmann Store Sales dataset.

Inputs (read-only, never overwritten)::

    data/raw/train.csv
    data/raw/store.csv
    data/raw/test.csv
    data/raw/sample_submission.csv   (validated, not copied)

Outputs (written to ``processed_dir``)::

    store_clean.csv   - one row per store, with unknown-value flags
    train_clean.csv   - historical store-days, no rows removed
    test_clean.csv    - future store-days, Id preserved, no Sales/Customers
    train_merged.csv  - train_clean + store metadata
    test_merged.csv   - test_clean + store metadata

Cleaning decisions (simple, documented, and matching notebook 02):

1. ``StateHoliday`` is read as text so ``0`` / ``a`` / ``b`` / ``c`` stay
   consistent. Downstream code should also read it with
   ``dtype={"StateHoliday": "string"}``.
2. Store 815 has ``CompetitionOpenSinceYear == 1900``, which is implausible
   next to every other competition year (1961-2015). It is treated as
   unknown (set to NaN) before flagging / filling. No replacement year is
   invented.
3. ``has_competition_info`` is 1 when the competition month AND year were
   present and valid, else 0. ``has_promo2_info`` is 1 when all three
   Promo2 timing fields were present, else 0. The flags are computed
   *before* filling so that a filled 0 is never mistaken for a real value.
4. Missing ``CompetitionDistance`` (3 stores) is filled with the median
   (2325 m). The distance distribution is right-skewed (max 75,860 m), so
   the median is less sensitive than the mean. This is descriptive
   cleaning; for strict ML evaluation A3 must refit any learned imputation
   on training data only.
5. Missing competition month/year and Promo2 week/year are filled with 0
   and missing ``PromoInterval`` with ``"No Promo2"``. These zeros are
   placeholders for "unknown / not applicable", not real dates. The flags
   in (3) preserve the distinction.
6. Missing ``Open`` in test (11 rows, all Store 622) is filled from the
   store's own training history: the most common ``Open`` value for that
   store on that ``DayOfWeek`` (fallback: the store's overall mode, then
   1). For Rossmann this yields 1 for all 11 rows. The filled value is an
   estimate, not an observed fact.
7. No historical rows are removed. Closed days (``Open == 0``), open days
   with zero sales (54 rows), and absent store-days (33,121 pairs) are all
   retained as-is. Absent pairs are NOT turned into closed days or zero
   sales, and no rows are invented.
8. Merging is a left join on ``Store`` with ``validate="many_to_one"`` so
   every store-day keeps its row and the row count cannot multiply.
   Historical and prediction data stay separate; test never receives
   invented ``Sales`` or ``Customers``.

Importing this module does not run the pipeline. Call
:func:`clean_data` explicitly, or run the module as a script::

    python -m src.data_cleaning --raw-dir data/raw --processed-dir data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_FILES = ("train.csv", "store.csv", "test.csv", "sample_submission.csv")

# Column order is part of the contract with notebooks 03/04 and A2/A3.
STORE_CLEAN_COLUMNS = [
    "Store",
    "StoreType",
    "Assortment",
    "CompetitionDistance",
    "CompetitionOpenSinceMonth",
    "CompetitionOpenSinceYear",
    "Promo2",
    "Promo2SinceWeek",
    "Promo2SinceYear",
    "PromoInterval",
    "has_competition_info",
    "has_promo2_info",
]
TRAIN_CLEAN_COLUMNS = [
    "Store",
    "DayOfWeek",
    "Date",
    "Sales",
    "Customers",
    "Open",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
]
TEST_CLEAN_COLUMNS = [
    "Id",
    "Store",
    "DayOfWeek",
    "Date",
    "Open",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
]


def _load_raw(raw_dir: Path):
    """Load the four raw files with stable dtypes."""
    missing = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required raw file(s) in {raw_dir}: {', '.join(missing)}"
        )
    train = pd.read_csv(
        raw_dir / "train.csv", low_memory=False, dtype={"StateHoliday": "string"}
    )
    store = pd.read_csv(raw_dir / "store.csv")
    test = pd.read_csv(raw_dir / "test.csv", dtype={"StateHoliday": "string"})
    sample_sub = pd.read_csv(raw_dir / "sample_submission.csv")
    return train, store, test, sample_sub


def _clean_store(store: pd.DataFrame) -> pd.DataFrame:
    """Clean store metadata and add unknown-value flags."""
    store_clean = store.copy()

    # Implausible competition year (Store 815) -> unknown.
    store_clean.loc[
        store_clean["CompetitionOpenSinceYear"] == 1900,
        "CompetitionOpenSinceYear",
    ] = np.nan

    # Flags BEFORE filling, so placeholders are never read as real values.
    store_clean["has_competition_info"] = (
        store_clean["CompetitionOpenSinceMonth"].notna()
        & store_clean["CompetitionOpenSinceYear"].notna()
    ).astype(int)
    store_clean["has_promo2_info"] = (
        store_clean[["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]]
        .notna()
        .all(axis=1)
    ).astype(int)

    # Median fill for the 3 missing distances.
    median_distance = store_clean["CompetitionDistance"].median()
    store_clean["CompetitionDistance"] = store_clean["CompetitionDistance"].fillna(
        median_distance
    )

    # Placeholder zeros for unknown dates (flagged above).
    store_clean[["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]] = (
        store_clean[["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear"]].fillna(0)
    )
    store_clean[["Promo2SinceWeek", "Promo2SinceYear"]] = store_clean[
        ["Promo2SinceWeek", "Promo2SinceYear"]
    ].fillna(0)
    store_clean["PromoInterval"] = store_clean["PromoInterval"].fillna("No Promo2")

    return store_clean[STORE_CLEAN_COLUMNS]


def _fill_test_open(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Fill missing test ``Open`` from each store's training history.

    For each missing row, use the most common ``Open`` value of that store
    on that ``DayOfWeek`` in train; fall back to the store's overall mode,
    then to 1 (open). Only rows that are actually missing are changed.
    """
    test_clean = test.copy()
    missing_mask = test_clean["Open"].isna()
    if not missing_mask.any():
        return test_clean

    # Store x DayOfWeek mode from history.
    mode_by_store_dow = (
        train.groupby(["Store", "DayOfWeek"])["Open"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("mode_open")
        .reset_index()
    )
    mode_by_store = (
        train.groupby("Store")["Open"]
        .agg(lambda s: s.mode().iloc[0])
        .rename("store_mode_open")
        .reset_index()
    )

    missing_rows = test_clean.loc[missing_mask, ["Store", "DayOfWeek"]].copy()
    missing_rows = missing_rows.merge(
        mode_by_store_dow, on=["Store", "DayOfWeek"], how="left"
    ).merge(mode_by_store, on="Store", how="left")
    missing_rows["fill_value"] = (
        missing_rows["mode_open"]
        .fillna(missing_rows["store_mode_open"])
        .fillna(1)
        .astype(int)
    )
    test_clean.loc[missing_mask, "Open"] = missing_rows["fill_value"].values
    return test_clean


def clean_data(raw_dir, processed_dir):
    """Clean the raw files and write the five processed files.

    Parameters
    ----------
    raw_dir : str or pathlib.Path
        Directory containing the raw CSV files.
    processed_dir : str or pathlib.Path
        Directory the processed CSV files are written to (created if
        needed). Raw files are never modified.

    Returns
    -------
    dict
        Mapping of output name -> ``pathlib.Path`` for the five files,
        plus a ``"shapes"`` entry with ``(rows, cols)`` per file.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    train, store, test, sample_sub = _load_raw(raw_dir)

    # --- Validate inputs ------------------------------------------------
    if store.duplicated(subset=["Store"]).any():
        raise ValueError("store.csv must have unique Store values.")
    if train.duplicated(subset=["Store", "Date"]).any():
        raise ValueError("train.csv must have unique (Store, Date) pairs.")
    if test.duplicated(subset=["Store", "Date"]).any():
        raise ValueError("test.csv must have unique (Store, Date) pairs.")
    if test.duplicated(subset=["Id"]).any():
        raise ValueError("test.csv must have unique Id values.")
    if set(sample_sub["Id"]) != set(test["Id"]):
        raise ValueError("sample_submission.csv Id values must match test.csv Id values.")
    unknown_train_stores = set(train["Store"].unique()) - set(store["Store"].unique())
    unknown_test_stores = set(test["Store"].unique()) - set(store["Store"].unique())
    if unknown_train_stores or unknown_test_stores:
        raise ValueError(
            "Store values without metadata: "
            f"train={sorted(unknown_train_stores)[:5]}, "
            f"test={sorted(unknown_test_stores)[:5]}"
        )

    # --- Clean ----------------------------------------------------------
    store_clean = _clean_store(store)

    train_clean = train.copy()
    train_clean["StateHoliday"] = train_clean["StateHoliday"].astype("string")
    train_clean = train_clean[TRAIN_CLEAN_COLUMNS]

    test_clean = _fill_test_open(test, train)
    test_clean["StateHoliday"] = test_clean["StateHoliday"].astype("string")
    test_clean = test_clean[TEST_CLEAN_COLUMNS]

    # --- Merge (left, many-to-one) --------------------------------------
    train_merged = train_clean.merge(
        store_clean, on="Store", how="left", validate="many_to_one"
    )
    test_merged = test_clean.merge(
        store_clean, on="Store", how="left", validate="many_to_one"
    )

    # --- Validate outputs -----------------------------------------------
    if len(train_merged) != len(train_clean):
        raise ValueError("Train merge changed the row count.")
    if len(test_merged) != len(test_clean):
        raise ValueError("Test merge changed the row count.")
    if train_merged.duplicated(subset=["Store", "Date"]).any():
        raise ValueError("train_merged has duplicate (Store, Date) pairs.")
    if test_merged.duplicated(subset=["Store", "Date"]).any():
        raise ValueError("test_merged has duplicate (Store, Date) pairs.")
    if "Sales" in test_merged.columns or "Customers" in test_merged.columns:
        raise ValueError("test_merged must not contain Sales or Customers.")
    for name, frame in (
        ("store_clean", store_clean),
        ("train_clean", train_clean),
        ("test_clean", test_clean),
        ("train_merged", train_merged),
        ("test_merged", test_merged),
    ):
        if frame.isna().sum().sum() != 0:
            raise ValueError(f"{name} still contains missing values.")

    # --- Write ----------------------------------------------------------
    outputs = {
        "store_clean": processed_dir / "store_clean.csv",
        "train_clean": processed_dir / "train_clean.csv",
        "test_clean": processed_dir / "test_clean.csv",
        "train_merged": processed_dir / "train_merged.csv",
        "test_merged": processed_dir / "test_merged.csv",
    }
    store_clean.to_csv(outputs["store_clean"], index=False)
    train_clean.to_csv(outputs["train_clean"], index=False)
    test_clean.to_csv(outputs["test_clean"], index=False)
    train_merged.to_csv(outputs["train_merged"], index=False)
    test_merged.to_csv(outputs["test_merged"], index=False)

    result = dict(outputs)
    result["shapes"] = {
        "store_clean": tuple(store_clean.shape),
        "train_clean": tuple(train_clean.shape),
        "test_clean": tuple(test_clean.shape),
        "train_merged": tuple(train_merged.shape),
        "test_merged": tuple(test_merged.shape),
    }
    print("Cleaned and merged files written to:", processed_dir)
    for name, shape in result["shapes"].items():
        print(f"  {name}: {shape[0]:,} rows x {shape[1]} cols")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean Rossmann raw data.")
    parser.add_argument(
        "--raw-dir", default="data/raw", help="Raw CSV directory (default: data/raw)."
    )
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Processed CSV directory (default: data/processed).",
    )
    args = parser.parse_args()
    clean_data(args.raw_dir, args.processed_dir)
