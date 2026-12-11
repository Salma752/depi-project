"""Tests for src/data_understanding.py and src/data_cleaning.py.

These tests use small synthetic raw files so they run quickly. They check
schema validation, key uniqueness, missing-value handling, row-count
preservation, join correctness, raw-file immutability and repeatability.
"""

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_cleaning import clean_data
from src.data_understanding import profile_data


def _write_raw(raw_dir: Path) -> None:
    """Write a tiny raw dataset exercising every cleaning branch."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    store = pd.DataFrame(
        {
            "Store": [1, 2, 3, 4],
            "StoreType": ["a", "b", "a", "c"],
            "Assortment": ["a", "b", "c", "a"],
            # Store 2 has no distance; store 3 has no competition dates.
            "CompetitionDistance": [1000.0, None, 2000.0, 3000.0],
            "CompetitionOpenSinceMonth": [1.0, 2.0, None, 1.0],
            # Store 4 has the implausible year 1900.
            "CompetitionOpenSinceYear": [2010.0, 2011.0, None, 1900.0],
            "Promo2": [1, 0, 1, 0],
            "Promo2SinceWeek": [10.0, None, 20.0, None],
            "Promo2SinceYear": [2012.0, None, 2013.0, None],
            "PromoInterval": ["Jan,Apr,Jul,Oct", None, "Feb,May,Aug,Nov", None],
        }
    )
    store.to_csv(raw_dir / "store.csv", index=False)

    train = pd.DataFrame(
        {
            "Store": [1, 1, 1, 2, 3, 4],
            "DayOfWeek": [1, 2, 3, 1, 1, 1],
            "Date": [
                "2024-01-01",
                "2024-01-02",
                "2024-01-03",
                "2024-01-01",
                "2024-01-01",
                "2024-01-01",
            ],
            "Sales": [100, 0, 200, 50, 0, 80],
            "Customers": [10, 0, 20, 5, 0, 8],
            # Row 2 is closed; row 5 is open with zero sales (kept as-is).
            "Open": [1, 0, 1, 1, 1, 1],
            "Promo": [0, 0, 1, 0, 0, 0],
            "StateHoliday": ["0", "0", "a", "0", "b", "0"],
            "SchoolHoliday": [0, 0, 0, 1, 0, 0],
        }
    )
    train.to_csv(raw_dir / "train.csv", index=False)

    test = pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "Store": [1, 2, 1],
            "DayOfWeek": [4, 4, 5],
            "Date": ["2024-01-04", "2024-01-04", "2024-01-05"],
            # Store 2 has a missing Open (filled from its history: 1).
            "Open": [1.0, None, 0.0],
            "Promo": [1, 0, 0],
            "StateHoliday": ["0", "0", "a"],
            "SchoolHoliday": [0, 0, 0],
        }
    )
    test.to_csv(raw_dir / "test.csv", index=False)

    pd.DataFrame({"Id": [1, 2, 3], "Sales": [0, 0, 0]}).to_csv(
        raw_dir / "sample_submission.csv", index=False
    )


def _hash_files(directory: Path) -> dict:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.csv"))
    }


def test_profile_data_reports_shapes_and_keys(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    profile = profile_data(raw_dir)

    assert profile["train"]["shape"] == (6, 9)
    assert profile["store"]["shape"] == (4, 10)
    assert profile["test"]["shape"] == (3, 8)
    assert profile["sample_submission"]["shape"] == (3, 2)
    assert profile["train"]["duplicate_store_date"] == 0
    assert profile["store"]["duplicate_store"] == 0
    assert profile["test"]["duplicate_id"] == 0
    assert profile["train_test"]["only_in_train"] == ["Customers", "Sales"]
    assert profile["train_test"]["only_in_test"] == ["Id"]
    assert profile["train_test"]["sample_submission_ids_match_test"] is True
    assert profile["unusual_values"]["test_open_missing"] == 1
    assert profile["unusual_values"]["test_open_missing_stores"] == [2]
    assert profile["unusual_values"]["train_open_with_zero_sales"] == 1
    assert profile["unusual_values"]["train_closed_rows"] == 1


def test_clean_data_outputs_and_rules(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _write_raw(raw_dir)
    before = _hash_files(raw_dir)

    result = clean_data(raw_dir, processed_dir)

    # Raw files must be untouched.
    assert _hash_files(raw_dir) == before

    assert result["shapes"]["store_clean"] == (4, 12)
    assert result["shapes"]["train_clean"] == (6, 9)
    assert result["shapes"]["test_clean"] == (3, 8)
    assert result["shapes"]["train_merged"] == (6, 20)
    assert result["shapes"]["test_merged"] == (3, 19)

    store_clean = pd.read_csv(processed_dir / "store_clean.csv")
    # Median of [1000, 2000, 3000] is 2000.
    assert store_clean.loc[store_clean["Store"] == 2, "CompetitionDistance"].iloc[0] == 2000.0
    # Store 3: unknown competition dates -> flag 0, placeholder 0.
    row3 = store_clean[store_clean["Store"] == 3].iloc[0]
    assert row3["has_competition_info"] == 0
    assert row3["CompetitionOpenSinceMonth"] == 0.0
    assert row3["CompetitionOpenSinceYear"] == 0.0
    # Store 4: year 1900 treated as unknown.
    row4 = store_clean[store_clean["Store"] == 4].iloc[0]
    assert row4["has_competition_info"] == 0
    assert row4["CompetitionOpenSinceYear"] == 0.0
    # Store 1: known competition and Promo2.
    row1 = store_clean[store_clean["Store"] == 1].iloc[0]
    assert row1["has_competition_info"] == 1
    assert row1["has_promo2_info"] == 1
    # Store 2: no Promo2 -> flag 0 and "No Promo2".
    row2 = store_clean[store_clean["Store"] == 2].iloc[0]
    assert row2["has_promo2_info"] == 0
    assert row2["PromoInterval"] == "No Promo2"
    assert store_clean.isna().sum().sum() == 0

    train_clean = pd.read_csv(
        processed_dir / "train_clean.csv", dtype={"StateHoliday": "string"}
    )
    # No rows removed: closed day and open zero-sales day are kept.
    assert len(train_clean) == 6
    assert ((train_clean["Open"] == 0) & (train_clean["Sales"] == 0)).sum() == 1
    assert ((train_clean["Open"] == 1) & (train_clean["Sales"] == 0)).sum() == 1
    assert train_clean.duplicated(subset=["Store", "Date"]).sum() == 0

    test_clean = pd.read_csv(
        processed_dir / "test_clean.csv", dtype={"StateHoliday": "string"}
    )
    assert test_clean["Open"].isna().sum() == 0
    assert test_clean.loc[test_clean["Id"] == 2, "Open"].iloc[0] == 1
    assert "Sales" not in test_clean.columns
    assert "Customers" not in test_clean.columns

    train_merged = pd.read_csv(
        processed_dir / "train_merged.csv", dtype={"StateHoliday": "string"}
    )
    test_merged = pd.read_csv(
        processed_dir / "test_merged.csv", dtype={"StateHoliday": "string"}
    )
    assert len(train_merged) == len(train_clean)
    assert len(test_merged) == len(test_clean)
    assert train_merged.duplicated(subset=["Store", "Date"]).sum() == 0
    assert test_merged.duplicated(subset=["Store", "Date"]).sum() == 0
    assert train_merged["Store"].isin(store_clean["Store"]).all()
    assert test_merged["Store"].isin(store_clean["Store"]).all()
    assert "Sales" not in test_merged.columns
    assert "Customers" not in test_merged.columns
    assert "Id" in test_merged.columns


def test_clean_data_is_repeatable(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    first = clean_data(raw_dir, tmp_path / "processed1")
    second = clean_data(raw_dir, tmp_path / "processed2")
    assert first["shapes"] == second["shapes"]
    for name in ("store_clean", "train_clean", "test_clean", "train_merged", "test_merged"):
        assert (tmp_path / "processed1" / f"{name}.csv").read_bytes() == (
            tmp_path / "processed2" / f"{name}.csv"
        ).read_bytes()


def test_clean_data_rejects_duplicate_store(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    store = pd.read_csv(raw_dir / "store.csv")
    pd.concat([store, store.iloc[[0]]], ignore_index=True).to_csv(
        raw_dir / "store.csv", index=False
    )
    with pytest.raises(ValueError, match="unique Store"):
        clean_data(raw_dir, tmp_path / "processed")


def test_clean_data_rejects_duplicate_store_date(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    train = pd.read_csv(raw_dir / "train.csv")
    pd.concat([train, train.iloc[[0]]], ignore_index=True).to_csv(
        raw_dir / "train.csv", index=False
    )
    with pytest.raises(ValueError, match=r"unique \(Store, Date\)"):
        clean_data(raw_dir, tmp_path / "processed")


def test_clean_data_rejects_unknown_store(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    train = pd.read_csv(raw_dir / "train.csv")
    train.loc[0, "Store"] = 999
    train.to_csv(raw_dir / "train.csv", index=False)
    with pytest.raises(ValueError, match="without metadata"):
        clean_data(raw_dir, tmp_path / "processed")
