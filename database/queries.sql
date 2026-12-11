-- Retail Demand & Sales Intelligence Platform (Rossmann Store Sales)
-- Analytical SQL queries over database/retail.db (SQLite).
--
-- KPI definitions (read this first):
--   * Grain is one store-day row in daily_sales.
--   * "Total sales" = SUM(Sales). Closed days contribute 0, so including
--     them does not change totals.
--   * "Average daily sales" = AVG(Sales) over store-day rows. The
--     all-rows average INCLUDES closed days (Sales = 0) and therefore
--     understates open-day performance. Where it matters, an open-only
--     average (WHERE Open = 1) is shown alongside and labelled as such.
--   * Absent store-days (33,121 pairs with no row at all) are NOT in the
--     database and are NOT treated as closed days or zero sales.
--   * Products and geographic regions are unavailable in Rossmann and
--     are not queried here.
--
-- Run a query with:  sqlite3 database/retail.db < database/queries.sql
-- or execute statements one by one in any SQLite client.

-- ---------------------------------------------------------------------------
-- Q01. Total sales (all historical store-days, closed days included as 0)
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day_all_rows
FROM daily_sales;

-- ---------------------------------------------------------------------------
-- Q02. Average daily sales: all rows vs open days only
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*) AS all_rows,
    AVG(Sales) AS avg_all_rows_incl_closed,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_open_days_only,
    AVG(CASE WHEN Open = 1 THEN Customers END) AS avg_customers_open_days_only
FROM daily_sales;

-- ---------------------------------------------------------------------------
-- Q03. Sales by date (one row per calendar date)
-- ---------------------------------------------------------------------------
SELECT
    Date,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    SUM(Open) AS open_store_days
FROM daily_sales
GROUP BY Date
ORDER BY Date;

-- ---------------------------------------------------------------------------
-- Q04. Sales by month (year-month, chronological)
-- ---------------------------------------------------------------------------
SELECT
    strftime('%Y-%m', Date) AS year_month,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY year_month
ORDER BY year_month;

-- ---------------------------------------------------------------------------
-- Q05. Sales by store (all 1,115 stores)
-- ---------------------------------------------------------------------------
SELECT
    Store,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY Store
ORDER BY Store;

-- ---------------------------------------------------------------------------
-- Q06. Sales by store type (join to stores)
-- ---------------------------------------------------------------------------
SELECT
    s.StoreType,
    COUNT(*) AS store_day_rows,
    COUNT(DISTINCT s.Store) AS n_stores,
    SUM(d.Sales) AS total_sales,
    AVG(d.Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN d.Open = 1 THEN d.Sales END) AS avg_sales_open_days_only
FROM daily_sales AS d
JOIN stores AS s ON s.Store = d.Store
GROUP BY s.StoreType
ORDER BY s.StoreType;

-- ---------------------------------------------------------------------------
-- Q07. Sales by assortment (join to stores)
-- ---------------------------------------------------------------------------
SELECT
    s.Assortment,
    COUNT(*) AS store_day_rows,
    COUNT(DISTINCT s.Store) AS n_stores,
    SUM(d.Sales) AS total_sales,
    AVG(d.Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN d.Open = 1 THEN d.Sales END) AS avg_sales_open_days_only
FROM daily_sales AS d
JOIN stores AS s ON s.Store = d.Store
GROUP BY s.Assortment
ORDER BY s.Assortment;

-- ---------------------------------------------------------------------------
-- Q08. Highest-performing stores by total sales (top 10)
-- ---------------------------------------------------------------------------
SELECT
    Store,
    SUM(Sales) AS total_sales,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only,
    COUNT(*) AS store_day_rows
FROM daily_sales
GROUP BY Store
ORDER BY total_sales DESC
LIMIT 10;

-- ---------------------------------------------------------------------------
-- Q09. Lowest-performing stores by total sales (bottom 10)
-- ---------------------------------------------------------------------------
SELECT
    Store,
    SUM(Sales) AS total_sales,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only,
    COUNT(*) AS store_day_rows
FROM daily_sales
GROUP BY Store
ORDER BY total_sales ASC
LIMIT 10;

-- ---------------------------------------------------------------------------
-- Q10. Promotion comparison: Promo = 0 vs 1 (all rows and open-only)
-- ---------------------------------------------------------------------------
SELECT
    Promo,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only,
    AVG(CASE WHEN Open = 1 THEN Customers END) AS avg_customers_open_days_only
FROM daily_sales
GROUP BY Promo
ORDER BY Promo;

-- ---------------------------------------------------------------------------
-- Q11. Holiday comparison: StateHoliday ('0', 'a', 'b', 'c')
-- ---------------------------------------------------------------------------
SELECT
    StateHoliday,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY StateHoliday
ORDER BY StateHoliday;

-- ---------------------------------------------------------------------------
-- Q12. Holiday comparison: SchoolHoliday (0 vs 1)
-- ---------------------------------------------------------------------------
SELECT
    SchoolHoliday,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY SchoolHoliday
ORDER BY SchoolHoliday;

-- ---------------------------------------------------------------------------
-- Q13. Open vs closed store days
-- ---------------------------------------------------------------------------
SELECT
    Open,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    SUM(CASE WHEN Sales = 0 THEN 1 ELSE 0 END) AS zero_sales_rows,
    SUM(CASE WHEN Customers = 0 THEN 1 ELSE 0 END) AS zero_customers_rows
FROM daily_sales
GROUP BY Open
ORDER BY Open;

-- ---------------------------------------------------------------------------
-- Q14. Seasonal pattern by day of week (1 = Monday .. 7 = Sunday)
-- ---------------------------------------------------------------------------
SELECT
    DayOfWeek,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only,
    AVG(Open) AS open_rate
FROM daily_sales
GROUP BY DayOfWeek
ORDER BY DayOfWeek;

-- ---------------------------------------------------------------------------
-- Q15. Seasonal pattern by month of year (01..12, pooled across years)
-- ---------------------------------------------------------------------------
SELECT
    strftime('%m', Date) AS month_of_year,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY month_of_year
ORDER BY month_of_year;

-- ---------------------------------------------------------------------------
-- Q16. Temporal pattern by year
-- ---------------------------------------------------------------------------
SELECT
    strftime('%Y', Date) AS year,
    COUNT(*) AS store_day_rows,
    SUM(Sales) AS total_sales,
    AVG(Sales) AS avg_sales_per_store_day,
    AVG(CASE WHEN Open = 1 THEN Sales END) AS avg_sales_open_days_only
FROM daily_sales
GROUP BY year
ORDER BY year;

-- ---------------------------------------------------------------------------
-- Q17. Forecast inputs overview (future prediction rows, no Sales)
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*) AS forecast_rows,
    COUNT(DISTINCT Store) AS n_stores,
    MIN(Date) AS first_date,
    MAX(Date) AS last_date,
    SUM(Open) AS open_rows,
    SUM(Promo) AS promo_rows
FROM forecast_inputs;

-- ---------------------------------------------------------------------------
-- Q18. Forecast inputs by date (one row per future date)
-- ---------------------------------------------------------------------------
SELECT
    Date,
    COUNT(*) AS forecast_rows,
    SUM(Open) AS open_rows,
    SUM(Promo) AS promo_rows
FROM forecast_inputs
GROUP BY Date
ORDER BY Date;
