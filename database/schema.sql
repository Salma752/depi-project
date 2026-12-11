-- Retail Demand & Sales Intelligence Platform (Rossmann Store Sales)
-- SQLite schema for the A1 data-engineering database.
--
-- Grain and keys:
--   * One historical observation = one store on one date.
--   * (Store, Date) is the historical observation key.
--   * Store alone is the store-metadata key.
--   * Id is the prediction-row key (test / sample_submission only).
--
-- Products and geographic regions are NOT available in Rossmann.
-- No product or region columns are invented here.
--
-- Dates are stored as ISO text (YYYY-MM-DD) so that SQLite date
-- functions (strftime, date) work directly. StateHoliday is stored as
-- text ('0', 'a', 'b', 'c') to preserve the source categories.
--
-- Run with:  sqlite3 database/retail.db < database/schema.sql
-- or via src/database.py (build_database).

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- 1. stores: one row per store (store metadata)
-- ---------------------------------------------------------------------------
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

-- ---------------------------------------------------------------------------
-- 2. daily_sales: historical daily sales (train)
--    Composite primary key (Store, Date); foreign key to stores.
--    Closed-store days (Open = 0, Sales = 0) are retained.
-- ---------------------------------------------------------------------------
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

-- ---------------------------------------------------------------------------
-- 3. forecast_inputs: future prediction inputs (test)
--    Preserves Id and store/date identity. No Sales / Customers columns:
--    they are historical-only and must not be invented for the future.
-- ---------------------------------------------------------------------------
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

-- ---------------------------------------------------------------------------
-- Lightweight indexes for the common analytical queries in queries.sql.
-- (Primary keys already index (Store, Date) and Id.)
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_daily_sales_date ON daily_sales (Date);
CREATE INDEX IF NOT EXISTS idx_daily_sales_open ON daily_sales (Open);
CREATE INDEX IF NOT EXISTS idx_daily_sales_promo ON daily_sales (Promo);
CREATE INDEX IF NOT EXISTS idx_daily_sales_state_holiday ON daily_sales (StateHoliday);
CREATE INDEX IF NOT EXISTS idx_daily_sales_school_holiday ON daily_sales (SchoolHoliday);
CREATE INDEX IF NOT EXISTS idx_stores_store_type ON stores (StoreType);
CREATE INDEX IF NOT EXISTS idx_stores_assortment ON stores (Assortment);
CREATE INDEX IF NOT EXISTS idx_forecast_inputs_date ON forecast_inputs (Date);
CREATE INDEX IF NOT EXISTS idx_forecast_inputs_store ON forecast_inputs (Store);
