"""Tests for src/database.py (SQLite build, integrity, SQL/Pandas agreement)."""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_cleaning import clean_data
from src.database import build_database

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_data_engineering import _write_raw  # noqa: E402


def _build(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _write_raw(raw_dir)
    clean_data(raw_dir, processed_dir)
    db_path = tmp_path / "retail.db"
    result = build_database(processed_dir, db_path)
    return processed_dir, db_path, result


def test_build_database_row_counts_and_foreign_keys(tmp_path):
    processed_dir, db_path, result = _build(tmp_path)

    assert result["row_counts"] == {
        "stores": 4,
        "daily_sales": 6,
        "forecast_inputs": 3,
    }
    assert result["foreign_key_violations"] == 0

    connection = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {"stores", "daily_sales", "forecast_inputs"} <= tables
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        # Every daily_sales / forecast_inputs store must exist in stores.
        assert connection.execute(
            "SELECT COUNT(*) FROM daily_sales "
            "WHERE Store NOT IN (SELECT Store FROM stores)"
        ).fetchone()[0] == 0
        assert connection.execute(
            "SELECT COUNT(*) FROM forecast_inputs "
            "WHERE Store NOT IN (SELECT Store FROM stores)"
        ).fetchone()[0] == 0
        # Primary-key uniqueness: (Store, Date) in daily_sales.
        assert connection.execute(
            "SELECT COUNT(*) FROM (SELECT Store, Date FROM daily_sales "
            "GROUP BY Store, Date HAVING COUNT(*) > 1)"
        ).fetchone()[0] == 0
    finally:
        connection.close()


def test_sql_pandas_kpi_agreement(tmp_path):
    processed_dir, db_path, _ = _build(tmp_path)
    train = pd.read_csv(
        processed_dir / "train_clean.csv", dtype={"StateHoliday": "string"}
    )
    store = pd.read_csv(processed_dir / "store_clean.csv")
    merged = train.merge(store, on="Store", how="left")

    connection = sqlite3.connect(str(db_path))
    try:
        # Total sales.
        sql_total = connection.execute(
            "SELECT SUM(Sales) FROM daily_sales"
        ).fetchone()[0]
        assert sql_total == int(train["Sales"].sum())

        # Average sales per store-day (all rows, closed days included).
        sql_avg = connection.execute(
            "SELECT AVG(Sales) FROM daily_sales"
        ).fetchone()[0]
        assert abs(sql_avg - float(train["Sales"].mean())) < 1e-9

        # Open-only average.
        sql_open_avg = connection.execute(
            "SELECT AVG(Sales) FROM daily_sales WHERE Open = 1"
        ).fetchone()[0]
        assert abs(sql_open_avg - float(train.loc[train["Open"] == 1, "Sales"].mean())) < 1e-9

        # Sales by store type.
        sql_by_type = dict(
            connection.execute(
                "SELECT s.StoreType, SUM(d.Sales) FROM daily_sales d "
                "JOIN stores s ON s.Store = d.Store GROUP BY s.StoreType"
            ).fetchall()
        )
        pandas_by_type = (
            merged.groupby("StoreType")["Sales"].sum().to_dict()
        )
        assert sql_by_type == {k: int(v) for k, v in pandas_by_type.items()}

        # Open vs closed counts.
        sql_open_counts = dict(
            connection.execute(
                "SELECT Open, COUNT(*) FROM daily_sales GROUP BY Open"
            ).fetchall()
        )
        assert sql_open_counts == {
            int(k): int(v) for k, v in train["Open"].value_counts().items()
        }
    finally:
        connection.close()


def test_build_database_is_repeatable(tmp_path):
    processed_dir, db_path, first = _build(tmp_path)
    second = build_database(processed_dir, db_path)
    assert second["row_counts"] == first["row_counts"]
    assert second["foreign_key_violations"] == 0
