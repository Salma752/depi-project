"""Build the SQLite analytical database from the processed CSV files.

The database is generated locally from ``data/processed/`` and is not
committed to git. Tables (see ``database/schema.sql``):

- ``stores``          - one row per store, primary key ``Store``.
- ``daily_sales``     - historical store-days, primary key
  ``(Store, Date)``, foreign key to ``stores``.
- ``forecast_inputs`` - future prediction inputs, primary key ``Id``,
  foreign key to ``stores``, unique ``(Store, Date)``. No ``Sales`` or
  ``Customers`` columns: they are historical-only.

Importing this module does not build anything. Call
:func:`build_database` explicitly, or run the module as a script::

    python -m src.database --processed-dir data/processed --db-path database/retail.db
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


# Fallback schema used only if database/schema.sql cannot be found next to
# this module. It mirrors database/schema.sql exactly.
_FALLBACK_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS stores (
    Store INTEGER PRIMARY KEY,
    StoreType TEXT NOT NULL,
    Assortment TEXT NOT NULL,
    CompetitionDistance REAL,
    CompetitionOpenSinceMonth REAL,
    CompetitionOpenSinceYear REAL,
    Promo2 INTEGER NOT NULL,
    Promo2SinceWeek REAL,
    Promo2SinceYear REAL,
    PromoInterval TEXT,
    has_competition_info INTEGER NOT NULL,
    has_promo2_info INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_sales (
    Store INTEGER NOT NULL,
    Date TEXT NOT NULL,
    DayOfWeek INTEGER NOT NULL,
    Sales INTEGER NOT NULL,
    Customers INTEGER NOT NULL,
    Open INTEGER NOT NULL,
    Promo INTEGER NOT NULL,
    StateHoliday TEXT NOT NULL,
    SchoolHoliday INTEGER NOT NULL,
    PRIMARY KEY (Store, Date),
    FOREIGN KEY (Store) REFERENCES stores (Store)
);

CREATE TABLE IF NOT EXISTS forecast_inputs (
    Id INTEGER PRIMARY KEY,
    Store INTEGER NOT NULL,
    Date TEXT NOT NULL,
    DayOfWeek INTEGER NOT NULL,
    Open INTEGER NOT NULL,
    Promo INTEGER NOT NULL,
    StateHoliday TEXT NOT NULL,
    SchoolHoliday INTEGER NOT NULL,
    FOREIGN KEY (Store) REFERENCES stores (Store),
    UNIQUE (Store, Date)
);

CREATE INDEX IF NOT EXISTS idx_daily_sales_date ON daily_sales (Date);
CREATE INDEX IF NOT EXISTS idx_daily_sales_open ON daily_sales (Open);
CREATE INDEX IF NOT EXISTS idx_daily_sales_promo ON daily_sales (Promo);
CREATE INDEX IF NOT EXISTS idx_daily_sales_state_holiday ON daily_sales (StateHoliday);
CREATE INDEX IF NOT EXISTS idx_daily_sales_school_holiday ON daily_sales (SchoolHoliday);
CREATE INDEX IF NOT EXISTS idx_stores_store_type ON stores (StoreType);
CREATE INDEX IF NOT EXISTS idx_stores_assortment ON stores (Assortment);
CREATE INDEX IF NOT EXISTS idx_forecast_inputs_date ON forecast_inputs (Date);
CREATE INDEX IF NOT EXISTS idx_forecast_inputs_store ON forecast_inputs (Store);
"""


def _load_schema() -> str:
    """Return the schema SQL, preferring database/schema.sql next to src/."""
    schema_path = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
    if schema_path.exists():
        return schema_path.read_text(encoding="utf-8")
    return _FALLBACK_SCHEMA


def _to_records(df: pd.DataFrame, columns: list[str]) -> list[tuple]:
    """Convert a dataframe slice to a list of tuples for executemany."""
    return [tuple(row) for row in df[columns].itertuples(index=False, name=None)]


def build_database(processed_dir, db_path):
    """Create a reproducible SQLite database from the processed files.

    Parameters
    ----------
    processed_dir : str or pathlib.Path
        Directory containing ``store_clean.csv``, ``train_clean.csv``
        and ``test_clean.csv`` (as produced by
        :func:`src.data_cleaning.clean_data`).
    db_path : str or pathlib.Path
        Path of the SQLite file to create. An existing file at this path
        is replaced so repeated runs are reproducible.

    Returns
    -------
    dict
        ``{"db_path": Path, "row_counts": {...}, "foreign_key_violations": int}``.
    """
    processed_dir = Path(processed_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    store = pd.read_csv(processed_dir / "store_clean.csv")
    train = pd.read_csv(
        processed_dir / "train_clean.csv", dtype={"StateHoliday": "string"}
    )
    test = pd.read_csv(
        processed_dir / "test_clean.csv", dtype={"StateHoliday": "string"}
    )

    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(str(db_path))
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(_load_schema())

        connection.executemany(
            """
            INSERT INTO stores (
                Store, StoreType, Assortment, CompetitionDistance,
                CompetitionOpenSinceMonth, CompetitionOpenSinceYear,
                Promo2, Promo2SinceWeek, Promo2SinceYear, PromoInterval,
                has_competition_info, has_promo2_info
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _to_records(
                store,
                [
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
                ],
            ),
        )
        connection.executemany(
            """
            INSERT INTO daily_sales (
                Store, Date, DayOfWeek, Sales, Customers, Open, Promo,
                StateHoliday, SchoolHoliday
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _to_records(
                train,
                [
                    "Store",
                    "Date",
                    "DayOfWeek",
                    "Sales",
                    "Customers",
                    "Open",
                    "Promo",
                    "StateHoliday",
                    "SchoolHoliday",
                ],
            ),
        )
        connection.executemany(
            """
            INSERT INTO forecast_inputs (
                Id, Store, Date, DayOfWeek, Open, Promo, StateHoliday,
                SchoolHoliday
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _to_records(
                test,
                [
                    "Id",
                    "Store",
                    "Date",
                    "DayOfWeek",
                    "Open",
                    "Promo",
                    "StateHoliday",
                    "SchoolHoliday",
                ],
            ),
        )
        connection.commit()

        row_counts = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("stores", "daily_sales", "forecast_inputs")
        }
        violations = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
    finally:
        connection.close()

    if row_counts["stores"] != len(store):
        raise ValueError("stores row count does not match store_clean.csv.")
    if row_counts["daily_sales"] != len(train):
        raise ValueError("daily_sales row count does not match train_clean.csv.")
    if row_counts["forecast_inputs"] != len(test):
        raise ValueError("forecast_inputs row count does not match test_clean.csv.")
    if violations:
        raise ValueError(f"Foreign-key violations found: {violations[:5]}")

    print("SQLite database written to:", db_path)
    for table, count in row_counts.items():
        print(f"  {table}: {count:,} rows")
    return {
        "db_path": db_path,
        "row_counts": row_counts,
        "foreign_key_violations": len(violations),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the SQLite database.")
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Processed CSV directory (default: data/processed).",
    )
    parser.add_argument(
        "--db-path",
        default="database/retail.db",
        help="SQLite output path (default: database/retail.db).",
    )
    args = parser.parse_args()
    build_database(args.processed_dir, args.db_path)
