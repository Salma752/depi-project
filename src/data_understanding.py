"""Data understanding / profiling for the Rossmann Store Sales dataset.

This module inspects the raw files in ``data/raw/`` without modifying them.
It answers the questions needed before cleaning:

- How many rows / columns does each file have?
- What are the column names and data types?
- How many values are missing?
- Are there duplicate rows or duplicate keys?
- What date range and store coverage do train / test have?
- Are the (Store, Date) and Store keys unique?
- How do train and test differ?
- Are there unusual or invalid values that need a cleaning decision?

The grain of the historical data is one row per store per date.
``Sales`` is the prediction target. ``Store`` + ``Date`` is the
historical observation key and ``Store`` alone is the store-metadata key.
``Customers`` exists only in the historical data.

Importing this module does not run the profiling. Call
:func:`profile_data` explicitly, or run the module as a script::

    python -m src.data_understanding --raw-dir data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_FILES = ("train.csv", "store.csv", "test.csv", "sample_submission.csv")


def _column_summary(df: pd.DataFrame) -> dict:
    """Return dtype / missing / unique counts per column."""
    return {
        col: {
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "unique": int(df[col].nunique(dropna=True)),
        }
        for col in df.columns
    }


def _date_summary(df: pd.DataFrame) -> dict:
    """Return min / max / n-unique for the Date column (if present)."""
    if "Date" not in df.columns:
        return {}
    dates = pd.to_datetime(df["Date"], errors="coerce")
    return {
        "min": str(dates.min().date()) if dates.notna().any() else None,
        "max": str(dates.max().date()) if dates.notna().any() else None,
        "n_dates": int(dates.nunique()),
        "invalid_dates": int(dates.isna().sum()),
    }


def _store_summary(df: pd.DataFrame) -> dict:
    """Return store coverage for a dataframe with a Store column."""
    if "Store" not in df.columns:
        return {}
    return {
        "n_stores": int(df["Store"].nunique()),
        "min_store": int(df["Store"].min()),
        "max_store": int(df["Store"].max()),
    }


def profile_data(raw_dir):
    """Profile the raw Rossmann files.

    Parameters
    ----------
    raw_dir : str or pathlib.Path
        Directory containing ``train.csv``, ``store.csv``, ``test.csv``
        and ``sample_submission.csv``.

    Returns
    -------
    dict
        A plain dictionary with one entry per file plus
        ``train_test`` differences and ``unusual_values`` findings.
        The dictionary is JSON-friendly except for the ``shape`` tuples.
        Nothing is written to disk and the raw files are never modified.
    """
    raw_dir = Path(raw_dir)
    missing_files = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"Missing required raw file(s) in {raw_dir}: {', '.join(missing_files)}"
        )

    # StateHoliday mixes "0" with "a"/"b"/"c", so read it as text to keep
    # the representation stable across reads.
    train = pd.read_csv(raw_dir / "train.csv", low_memory=False, dtype={"StateHoliday": "string"})
    store = pd.read_csv(raw_dir / "store.csv")
    test = pd.read_csv(raw_dir / "test.csv", dtype={"StateHoliday": "string"})
    sample_sub = pd.read_csv(raw_dir / "sample_submission.csv")

    profile = {}

    for name, df in (
        ("train", train),
        ("store", store),
        ("test", test),
        ("sample_submission", sample_sub),
    ):
        entry = {
            "shape": tuple(df.shape),
            "columns": list(df.columns),
            "dtypes": {col: str(df[col].dtype) for col in df.columns},
            "columns_summary": _column_summary(df),
            "missing_total": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        }
        entry.update(_date_summary(df))
        entry.update(_store_summary(df))
        profile[name] = entry

    # --- Key uniqueness -------------------------------------------------
    profile["train"]["duplicate_store_date"] = int(
        train.duplicated(subset=["Store", "Date"]).sum()
    )
    profile["test"]["duplicate_store_date"] = int(
        test.duplicated(subset=["Store", "Date"]).sum()
    )
    profile["test"]["duplicate_id"] = int(test.duplicated(subset=["Id"]).sum())
    profile["store"]["duplicate_store"] = int(store.duplicated(subset=["Store"]).sum())
    profile["sample_submission"]["duplicate_id"] = int(
        sample_sub.duplicated(subset=["Id"]).sum()
    )

    # --- Train / test differences ---------------------------------------
    train_dates = set(pd.to_datetime(train["Date"]).dt.date)
    test_dates = set(pd.to_datetime(test["Date"]).dt.date)
    train_stores = set(train["Store"].unique())
    test_stores = set(test["Store"].unique())
    profile["train_test"] = {
        "only_in_train": sorted(set(train.columns) - set(test.columns)),
        "only_in_test": sorted(set(test.columns) - set(train.columns)),
        "date_overlap": len(train_dates & test_dates),
        "train_date_min": min(train_dates).isoformat() if train_dates else None,
        "train_date_max": max(train_dates).isoformat() if train_dates else None,
        "test_date_min": min(test_dates).isoformat() if test_dates else None,
        "test_date_max": max(test_dates).isoformat() if test_dates else None,
        "stores_in_train": len(train_stores),
        "stores_in_test": len(test_stores),
        "stores_in_store_csv": int(store["Store"].nunique()),
        "test_stores_not_in_train": len(test_stores - train_stores),
        "test_stores_not_in_store": len(test_stores - set(store["Store"].unique())),
        "train_stores_not_in_store": len(train_stores - set(store["Store"].unique())),
        "sample_submission_ids_match_test": bool(
            set(sample_sub["Id"]) == set(test["Id"])
        ),
        "sample_submission_rows": int(len(sample_sub)),
        "test_rows": int(len(test)),
    }

    # --- Unusual / invalid values ---------------------------------------
    # DayOfWeek must agree with the calendar date (1=Monday .. 7=Sunday).
    train_dates_dt = pd.to_datetime(train["Date"])
    test_dates_dt = pd.to_datetime(test["Date"])
    profile["unusual_values"] = {
        "train_open_counts": {
            str(k): int(v) for k, v in train["Open"].value_counts(dropna=False).items()
        },
        "test_open_counts": {
            str(k): int(v) for k, v in test["Open"].value_counts(dropna=False).items()
        },
        "test_open_missing": int(test["Open"].isna().sum()),
        "test_open_missing_stores": sorted(
            int(s) for s in test.loc[test["Open"].isna(), "Store"].unique()
        ),
        "train_closed_rows": int((train["Open"] == 0).sum()),
        "train_closed_with_positive_sales": int(
            ((train["Open"] == 0) & (train["Sales"] > 0)).sum()
        ),
        "train_open_with_zero_sales": int(
            ((train["Open"] == 1) & (train["Sales"] == 0)).sum()
        ),
        "train_negative_sales": int((train["Sales"] < 0).sum()),
        "train_negative_customers": int((train["Customers"] < 0).sum()),
        "train_dayofweek_mismatch": int(
            (train["DayOfWeek"] != train_dates_dt.dt.day_of_week + 1).sum()
        ),
        "test_dayofweek_mismatch": int(
            (test["DayOfWeek"] != test_dates_dt.dt.day_of_week + 1).sum()
        ),
        "store_missing_competition_distance": int(
            store["CompetitionDistance"].isna().sum()
        ),
        "store_missing_competition_distance_stores": sorted(
            int(s)
            for s in store.loc[store["CompetitionDistance"].isna(), "Store"].unique()
        ),
        "store_missing_competition_dates": int(
            (
                store["CompetitionOpenSinceMonth"].isna()
                & store["CompetitionOpenSinceYear"].isna()
            ).sum()
        ),
        "store_competition_year_min": (
            float(store["CompetitionOpenSinceYear"].min())
            if store["CompetitionOpenSinceYear"].notna().any()
            else None
        ),
        "store_competition_year_max": (
            float(store["CompetitionOpenSinceYear"].max())
            if store["CompetitionOpenSinceYear"].notna().any()
            else None
        ),
        "store_competition_year_1900_stores": sorted(
            int(s)
            for s in store.loc[
                store["CompetitionOpenSinceYear"] == 1900, "Store"
            ].unique()
        ),
        "store_promo2_counts": {
            str(k): int(v) for k, v in store["Promo2"].value_counts(dropna=False).items()
        },
        "store_promo2_missing_timing": int(
            (
                (store["Promo2"] == 1)
                & store[["Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]]
                .isna()
                .any(axis=1)
            ).sum()
        ),
        "train_state_holiday_values": sorted(
            str(v) for v in train["StateHoliday"].unique()
        ),
        "test_state_holiday_values": sorted(
            str(v) for v in test["StateHoliday"].unique()
        ),
        # Absent store-days: possible (store x date) pairs minus rows.
        # These are NOT assumed to be closed days or zero sales.
        "train_absent_store_days": int(
            train["Store"].nunique() * train["Date"].nunique() - len(train)
        ),
    }

    _print_summary(profile)
    return profile


def _print_summary(profile: dict) -> None:
    """Print a short human-readable summary of the profile."""
    print("=== Rossmann raw-data profile ===")
    for name in ("train", "store", "test", "sample_submission"):
        entry = profile[name]
        rows, cols = entry["shape"]
        print(
            f"{name}: {rows:,} rows x {cols} cols | "
            f"missing cells: {entry['missing_total']:,} | "
            f"duplicate rows: {entry['duplicate_rows']:,}"
        )
    tt = profile["train_test"]
    print(
        f"Train dates {tt['train_date_min']}..{tt['train_date_max']} | "
        f"test dates {tt['test_date_min']}..{tt['test_date_max']} | "
        f"overlap: {tt['date_overlap']} days"
    )
    print(
        f"Stores: train={tt['stores_in_train']} test={tt['stores_in_test']} "
        f"store.csv={tt['stores_in_store_csv']}"
    )
    print(f"Only in train: {tt['only_in_train']} | only in test: {tt['only_in_test']}")
    uv = profile["unusual_values"]
    print(
        f"Test Open missing: {uv['test_open_missing']} "
        f"(stores {uv['test_open_missing_stores']}) | "
        f"open-with-zero-sales: {uv['train_open_with_zero_sales']} | "
        f"absent store-days: {uv['train_absent_store_days']:,}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile Rossmann raw data.")
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory containing the raw CSV files (default: data/raw).",
    )
    args = parser.parse_args()
    profile_data(args.raw_dir)
