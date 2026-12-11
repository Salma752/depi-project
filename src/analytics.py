"""Small, reusable descriptive analytics for the Rossmann store-day dataset.

The module reads the already-processed ``train_merged.csv`` table. It does not
clean, impute, expand, or otherwise rewrite sales data. In particular, an
unobserved Store/Date pair is never treated as a closed or zero-sales day.

Public functions return ordinary Pandas DataFrames and dictionaries so that
notebooks and future reporting interfaces can reuse the calculations without
re-implementing them. Importing this module does not load data or run analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Figures are saved to disk and must work in batch / headless environments.
matplotlib.use("Agg", force=True)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_FILE_NAME = "train_merged.csv"
PROMOTION_MATCH_MIN_DAYS = 20
PROMO2_MATCH_MIN_DAYS = 20

# The processed baseline contains these fields. Fields not needed by a given
# helper are still kept in the input frame and are not modified by this module.
LOAD_REQUIRED_COLUMNS = (
    "Store",
    "DayOfWeek",
    "Date",
    "Sales",
    "Customers",
    "Open",
    "Promo",
    "StateHoliday",
    "SchoolHoliday",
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
)

KPI_REQUIRED_COLUMNS = (
    "Store",
    "Date",
    "Sales",
    "Customers",
    "Open",
    "Promo",
    "StoreType",
    "Assortment",
)

STORE_REQUIRED_COLUMNS = (
    "Store",
    "Date",
    "Sales",
    "Open",
    "StoreType",
    "Assortment",
)

SALES_TREND_REQUIRED_COLUMNS = (
    "Store",
    "Date",
    "Sales",
    "Customers",
    "Open",
)

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    # Rossmann's PromoInterval values use the spelling "Sept".
    9: "Sept",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}
WEEKDAY_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}


def _require_columns(sales_df: pd.DataFrame, columns: tuple[str, ...], context: str) -> None:
    if not isinstance(sales_df, pd.DataFrame):
        raise TypeError(f"{context} expects a pandas DataFrame.")
    missing = [column for column in columns if column not in sales_df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {', '.join(missing)}")


def _date_values(sales_df: pd.DataFrame) -> pd.Series:
    """Return parsed dates without changing the caller's DataFrame."""
    dates = pd.to_datetime(sales_df["Date"], errors="raise")
    if dates.isna().any():
        raise ValueError("Date contains missing values; date-based analytics cannot continue.")
    return dates


def _validate_loaded_data(sales_df: pd.DataFrame, source: Path) -> None:
    """Fail fast on schema/key problems; never repair or drop any rows."""
    _require_columns(sales_df, LOAD_REQUIRED_COLUMNS, f"{source}")
    if sales_df.empty:
        raise ValueError(f"{source} contains no historical records.")

    critical = ["Store", "Date", "Sales", "Open"]
    missing_critical = sales_df[critical].isna().sum()
    missing_critical = {column: int(count) for column, count in missing_critical.items() if count}
    if missing_critical:
        raise ValueError(f"Missing values in key analytics fields: {missing_critical}")

    if sales_df.duplicated(["Store", "Date"]).any():
        duplicate_count = int(sales_df.duplicated(["Store", "Date"]).sum())
        raise ValueError(
            "Duplicate Store/Date rows would double-count observed store-days; "
            f"found {duplicate_count:,}. No rows were removed."
        )

    if not sales_df["Open"].isin([0, 1, False, True]).all():
        values = sales_df.loc[~sales_df["Open"].isin([0, 1, False, True]), "Open"].unique().tolist()
        raise ValueError(f"Open must contain only 0/1 (or boolean) values; found {values[:10]!r}.")


def load_sales_data(processed_dir: str | Path) -> pd.DataFrame:
    """Load and validate ``train_merged.csv`` from a processed-data folder.

    Args:
        processed_dir: Directory containing the processed historical table.

    Returns:
        A DataFrame with parsed ``Date`` values and ``StateHoliday`` preserved
        as strings (including the ``"0"`` category). No cleaning or imputation
        is performed here.

    Raises:
        FileNotFoundError: If ``train_merged.csv`` is not present.
        ValueError: If the expected schema, key fields, Store/Date uniqueness,
            or the binary ``Open`` field is invalid.
    """
    source = Path(processed_dir) / DATA_FILE_NAME
    if not source.is_file():
        raise FileNotFoundError(f"Processed sales file not found: {source}")

    sales_df = pd.read_csv(
        source,
        parse_dates=["Date"],
        dtype={"StateHoliday": "string"},
        low_memory=False,
    )
    # Parsing is explicit so malformed date values cannot silently survive as
    # object strings on Pandas versions with differing read_csv behavior.
    sales_df["Date"] = pd.to_datetime(sales_df["Date"], errors="raise")
    _validate_loaded_data(sales_df, source)
    return sales_df


def _date_span(sales_df: pd.DataFrame) -> tuple[pd.Timestamp | None, pd.Timestamp | None, int]:
    if sales_df.empty:
        return None, None, 0
    dates = _date_values(sales_df)
    start = dates.min()
    end = dates.max()
    span_days = int((end.normalize() - start.normalize()).days) + 1
    return start, end, span_days


def _spearman_correlation(left: pd.Series, right: pd.Series) -> float:
    """Spearman rank correlation using Pearson correlation of average ranks.

    This is the standard Spearman definition and avoids adding SciPy as a
    direct runtime dependency for a descriptive correlation.
    """
    paired = pd.concat([left, right], axis=1).dropna()
    if len(paired) < 2:
        return float("nan")
    ranked_left = paired.iloc[:, 0].rank(method="average")
    ranked_right = paired.iloc[:, 1].rank(method="average")
    if ranked_left.nunique() < 2 or ranked_right.nunique() < 2:
        return float("nan")
    correlation = ranked_left.corr(ranked_right)
    return float(correlation) if pd.notna(correlation) else float("nan")


def _indicator_summary(sales_df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Summarize a flag/category using observed rows and open rows separately."""
    _require_columns(sales_df, (column, "Sales", "Open"), f"_indicator_summary({column})")
    output_columns = [
        column,
        "observed_store_days",
        "open_store_days",
        "closed_store_days",
        "open_rate",
        "total_sales_observed_store_days",
        "mean_sales_per_observed_store_day",
        "median_sales_per_observed_store_day",
        "total_sales_on_open_store_days",
        "mean_sales_per_open_store_day",
        "median_sales_per_open_store_day",
    ]
    if sales_df.empty:
        return pd.DataFrame(columns=output_columns)

    work = sales_df[[column, "Sales", "Open"]].copy()
    work["_is_open"] = work["Open"].eq(1)
    work["_is_closed"] = work["Open"].eq(0)

    observed = work.groupby(column, dropna=False, observed=True).agg(
        observed_store_days=("Sales", "size"),
        open_store_days=("_is_open", "sum"),
        closed_store_days=("_is_closed", "sum"),
        open_rate=("Open", "mean"),
        total_sales_observed_store_days=("Sales", "sum"),
        mean_sales_per_observed_store_day=("Sales", "mean"),
        median_sales_per_observed_store_day=("Sales", "median"),
    )
    open_rows = work.loc[work["_is_open"]]
    open_summary = open_rows.groupby(column, dropna=False, observed=True).agg(
        total_sales_on_open_store_days=("Sales", "sum"),
        mean_sales_per_open_store_day=("Sales", "mean"),
        median_sales_per_open_store_day=("Sales", "median"),
    )
    result = observed.join(open_summary, how="left").reset_index()
    result["open_store_days"] = result["open_store_days"].fillna(0).astype("int64")
    result["closed_store_days"] = result["closed_store_days"].fillna(0).astype("int64")
    # Zero here means there were no observed open rows in that group. It does
    # not mean that unobserved Store/Date pairs were filled in.
    result["total_sales_on_open_store_days"] = result["total_sales_on_open_store_days"].fillna(0.0)
    return result[output_columns]


def _promotion_kpi(summary: pd.DataFrame, flag_column: str, value: int) -> dict[str, Any]:
    matching = summary.loc[summary[flag_column].eq(value)]
    if matching.empty:
        return {
            "observed_store_days": 0,
            "open_store_days": 0,
            "closed_store_days": 0,
            "total_sales_on_open_store_days": 0.0,
            "average_sales_per_open_store_day": None,
            "open_rate": None,
        }
    row = matching.iloc[0]
    mean_sales = row["mean_sales_per_open_store_day"]
    open_rate = row["open_rate"]
    return {
        "observed_store_days": int(row["observed_store_days"]),
        "open_store_days": int(row["open_store_days"]),
        "closed_store_days": int(row["closed_store_days"]),
        "total_sales_on_open_store_days": float(row["total_sales_on_open_store_days"]),
        "average_sales_per_open_store_day": None if pd.isna(mean_sales) else float(mean_sales),
        "open_rate": None if pd.isna(open_rate) else float(open_rate),
    }


def _top_bottom_stores(
    store_performance: pd.DataFrame,
    limit: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if store_performance.empty:
        return [], [], "No stores are available to rank."

    common_metric = "mean_sales_per_open_store_day_common_dates"
    if common_metric in store_performance and store_performance[common_metric].notna().any():
        metric = common_metric
        open_count = "open_store_days_common_dates"
        basis = (
            "Mean sales per open store-day on common calendar dates represented for every store; "
            "this is the like-for-like ranking measure."
        )
    else:
        metric = "mean_sales_per_open_store_day"
        open_count = "open_store_days"
        basis = (
            "Mean sales per observed open store-day over each store's available records; "
            "no shared calendar-date window was available. Compare coverage counts."
        )

    eligible = store_performance.dropna(subset=[metric]).copy()

    def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        for _, row in frame.iterrows():
            values.append(
                {
                    "store": row["Store"].item() if hasattr(row["Store"], "item") else row["Store"],
                    "average_sales_per_open_store_day": float(row[metric]),
                    "open_store_days_in_ranking_window": int(row[open_count]),
                    "observed_store_days": int(row["observed_store_days"]),
                    "date_coverage_pct": float(row["date_coverage_pct"]),
                }
            )
        return values

    top = eligible.nlargest(limit, metric)
    bottom = eligible.nsmallest(limit, metric)
    return records(top), records(bottom), basis


def _calculate_kpis(
    sales_df: pd.DataFrame,
    store_performance: pd.DataFrame | None = None,
) -> dict[str, Any]:
    _require_columns(sales_df, KPI_REQUIRED_COLUMNS, "calculate_kpis")
    if store_performance is None:
        store_performance = analyze_store_performance(sales_df)

    record_count = int(len(sales_df))
    sales = pd.to_numeric(sales_df["Sales"], errors="raise")
    open_mask = sales_df["Open"].eq(1)
    closed_mask = sales_df["Open"].eq(0)
    sales_observations = int(sales.notna().sum())
    open_sales_observations = int((open_mask & sales.notna()).sum())

    total_sales = sales.sum(min_count=1)
    total_customers = pd.to_numeric(sales_df["Customers"], errors="raise").sum(min_count=1)
    start, end, span_days = _date_span(sales_df)
    unique_dates = int(pd.to_datetime(sales_df["Date"], errors="raise").nunique())
    unique_stores = int(sales_df["Store"].nunique(dropna=True))
    unique_store_date_pairs = int(sales_df[["Store", "Date"]].drop_duplicates().shape[0])
    possible_store_date_pairs = unique_stores * span_days
    unobserved_pairs = max(0, possible_store_date_pairs - unique_store_date_pairs)

    promo_summary = _indicator_summary(sales_df, "Promo")
    top_stores, bottom_stores, ranking_basis = _top_bottom_stores(store_performance)

    average_observed = sales.mean()
    average_open = sales.loc[open_mask].mean()
    return {
        "historical_record_count": record_count,
        "number_of_stores": unique_stores,
        "date_start": None if start is None else start.date().isoformat(),
        "date_end": None if end is None else end.date().isoformat(),
        "calendar_days_observed": unique_dates,
        "calendar_days_in_span_inclusive": span_days,
        "potential_store_days_in_calendar_span": int(possible_store_date_pairs),
        "unobserved_store_date_pairs_in_calendar_span": int(unobserved_pairs),
        "duplicate_store_date_rows": int(sales_df.duplicated(["Store", "Date"]).sum()),
        "missing_values_by_column": {
            str(column): int(count)
            for column, count in sales_df.isna().sum().items()
        },
        "total_sales_revenue": 0.0 if pd.isna(total_sales) else float(total_sales),
        "sales_observations": sales_observations,
        "average_sales_per_observed_store_day": (
            None if pd.isna(average_observed) else float(average_observed)
        ),
        "open_store_days": int(open_mask.sum()),
        "closed_store_days": int(closed_mask.sum()),
        "unknown_open_status_store_days": int(sales_df["Open"].isna().sum()),
        "open_sales_observations": open_sales_observations,
        "average_sales_per_open_store_day": None if pd.isna(average_open) else float(average_open),
        "total_historical_customer_visits": (
            0 if pd.isna(total_customers) else int(total_customers)
        ),
        "customer_visit_observations": int(sales_df["Customers"].notna().sum()),
        "sales_without_promotion": _promotion_kpi(promo_summary, "Promo", 0),
        "sales_with_promotion": _promotion_kpi(promo_summary, "Promo", 1),
        "top_performing_stores": top_stores,
        "lowest_performing_stores": bottom_stores,
        "store_ranking_basis": ranking_basis,
        "denominator_definitions": {
            "total_sales_revenue": (
                "Sum of Sales on rows actually present in the processed table; "
                "no missing Store/Date pairs are filled."
            ),
            "average_sales_per_observed_store_day": (
                "Mean Sales per row with recorded Sales, including observed closed rows."
            ),
            "average_sales_per_open_store_day": (
                "Mean Sales on observed rows where Open=1, including open rows with zero Sales."
            ),
            "open_store_days_and_closed_store_days": (
                "Counts of observed rows classified Open=1 or Open=0; they are not counts of unique calendar dates."
            ),
            "total_historical_customer_visits": (
                "Sum of recorded Customers across observed store-days; not available for future prediction."
            ),
            "sales_with_and_without_promotion": (
                "The sales totals and means use observed open store-days; observed/open/closed counts and open rate are also returned."
            ),
        },
    }


def calculate_kpis(sales_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate business KPIs with explicit observed/open-day denominators.

    Returns a plain dictionary. ``total_sales_revenue`` sums the Sales values
    on observed rows only. ``average_sales_per_observed_store_day`` uses rows
    with Sales recorded (including observed closures); the open-day mean uses
    rows with ``Open == 1``. Counts of open/closed store-days are observed row
    counts, not calendar-day counts. The promotion entries compare open rows.
    Top/bottom stores are ranked by mean open-day sales in a common calendar
    window when one exists, never by total historical revenue.

    Args:
        sales_df: Processed historical rows with the columns in
            ``KPI_REQUIRED_COLUMNS``. Input rows are not changed.

    Returns:
        A dictionary with counts, date/coverage checks, total and mean sales,
        promotion-group summaries, top/bottom store records, and a
        ``denominator_definitions`` section. Undefined means/dates are ``None``.
        Empty DataFrames with the required columns return zero counts.
    """
    return _calculate_kpis(sales_df)


def _empty_trends() -> dict[str, pd.DataFrame]:
    return {
        "daily": pd.DataFrame(
            columns=[
                "date",
                "total_sales_observed_store_days",
                "observed_store_days",
                "observed_stores",
                "mean_sales_per_observed_store_day",
                "total_customer_visits_observed_store_days",
                "mean_customers_per_observed_store_day",
                "open_store_days",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "total_customer_visits_open_store_days",
                "mean_customers_per_open_store_day",
            ]
        ),
        "monthly": pd.DataFrame(
            columns=[
                "year_month",
                "total_sales_observed_store_days",
                "observed_store_days",
                "open_store_days",
                "mean_sales_per_observed_store_day",
                "mean_sales_per_open_store_day",
                "total_customer_visits_open_store_days",
                "mean_customers_per_open_store_day",
            ]
        ),
        "weekday": pd.DataFrame(
            columns=[
                "weekday_number",
                "weekday_name",
                "observed_store_days",
                "open_store_days",
                "open_rate",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "mean_customers_per_open_store_day",
            ]
        ),
        "month_of_year": pd.DataFrame(
            columns=[
                "month_number",
                "month_name",
                "open_store_days",
                "stores_represented",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "coverage_cohort",
            ]
        ),
    }


def analyze_sales_trends(sales_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return daily, monthly, weekday, and seasonal summary tables.

    ``daily`` and ``monthly`` include total observed sales, counts, and means.
    Open-day sales/customer metrics use only observed ``Open == 1`` rows.
    ``weekday`` derives its weekday from Date (Monday=1). ``month_of_year``
    uses stores with a row on every calendar date in the overall span where
    possible, so seasonal months compare a consistent store cohort; if there
    is no complete store, it falls back to observed rows and labels that fact.
    No missing Store/Date rows are synthesized.

    Args:
        sales_df: Historical rows with Store, Date, Sales, Customers, and Open.

    Returns:
        A mapping with four DataFrames: ``daily`` (one row per observed date),
        ``monthly`` (one row per observed year-month), ``weekday`` (one row per
        weekday number), and ``month_of_year`` (seasonal means with the coverage
        cohort identified). No absent dates or store-days are filled.
    """
    _require_columns(sales_df, SALES_TREND_REQUIRED_COLUMNS, "analyze_sales_trends")
    if sales_df.empty:
        return _empty_trends()

    dates = _date_values(sales_df)
    work = pd.DataFrame(
        {
            "date": dates,
            "Store": sales_df["Store"].to_numpy(),
            "Sales": pd.to_numeric(sales_df["Sales"], errors="raise").to_numpy(),
            "Customers": pd.to_numeric(sales_df["Customers"], errors="raise").to_numpy(),
            "Open": sales_df["Open"].to_numpy(),
        }
    )

    daily_observed = work.groupby("date", sort=True, observed=True).agg(
        total_sales_observed_store_days=("Sales", "sum"),
        observed_store_days=("Sales", "size"),
        observed_stores=("Store", "nunique"),
        mean_sales_per_observed_store_day=("Sales", "mean"),
        total_customer_visits_observed_store_days=("Customers", "sum"),
        mean_customers_per_observed_store_day=("Customers", "mean"),
    )
    open_rows = work.loc[work["Open"].eq(1)].copy()
    if open_rows.empty:
        daily_open = pd.DataFrame(
            columns=[
                "open_store_days",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "total_customer_visits_open_store_days",
                "mean_customers_per_open_store_day",
            ]
        )
    else:
        daily_open = open_rows.groupby("date", sort=True, observed=True).agg(
            open_store_days=("Sales", "size"),
            mean_sales_per_open_store_day=("Sales", "mean"),
            median_sales_per_open_store_day=("Sales", "median"),
            total_customer_visits_open_store_days=("Customers", "sum"),
            mean_customers_per_open_store_day=("Customers", "mean"),
        )
    daily = daily_observed.join(daily_open, how="left").reset_index()
    daily["open_store_days"] = daily["open_store_days"].fillna(0).astype("int64")

    work["year_month"] = work["date"].dt.to_period("M")
    monthly_observed = work.groupby("year_month", sort=True, observed=True).agg(
        total_sales_observed_store_days=("Sales", "sum"),
        observed_store_days=("Sales", "size"),
        mean_sales_per_observed_store_day=("Sales", "mean"),
    )
    monthly_open_rows = work.loc[work["Open"].eq(1)]
    if monthly_open_rows.empty:
        monthly_open = pd.DataFrame(
            columns=[
                "open_store_days",
                "mean_sales_per_open_store_day",
                "total_customer_visits_open_store_days",
                "mean_customers_per_open_store_day",
            ]
        )
    else:
        monthly_open = monthly_open_rows.groupby("year_month", sort=True, observed=True).agg(
            open_store_days=("Sales", "size"),
            mean_sales_per_open_store_day=("Sales", "mean"),
            total_customer_visits_open_store_days=("Customers", "sum"),
            mean_customers_per_open_store_day=("Customers", "mean"),
        )
    monthly = monthly_observed.join(monthly_open, how="left").reset_index()
    monthly["year_month"] = monthly["year_month"].astype(str)
    monthly["open_store_days"] = monthly["open_store_days"].fillna(0).astype("int64")

    work["weekday_number"] = work["date"].dt.day_of_week + 1
    weekday_observed = work.groupby("weekday_number", sort=True, observed=True).agg(
        observed_store_days=("Sales", "size"),
        open_rate=("Open", "mean"),
    )
    weekday_open_rows = work.loc[work["Open"].eq(1)]
    if weekday_open_rows.empty:
        weekday_open = pd.DataFrame(
            columns=[
                "open_store_days",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "mean_customers_per_open_store_day",
            ]
        )
    else:
        weekday_open = weekday_open_rows.groupby("weekday_number", sort=True, observed=True).agg(
            open_store_days=("Sales", "size"),
            mean_sales_per_open_store_day=("Sales", "mean"),
            median_sales_per_open_store_day=("Sales", "median"),
            mean_customers_per_open_store_day=("Customers", "mean"),
        )
    weekday = weekday_observed.join(weekday_open, how="left").reset_index()
    weekday["open_store_days"] = weekday["open_store_days"].fillna(0).astype("int64")
    weekday["weekday_name"] = weekday["weekday_number"].map(WEEKDAY_NAMES)
    weekday = weekday[
        [
            "weekday_number",
            "weekday_name",
            "observed_store_days",
            "open_store_days",
            "open_rate",
            "mean_sales_per_open_store_day",
            "median_sales_per_open_store_day",
            "mean_customers_per_open_store_day",
        ]
    ]

    start, _, span_days = _date_span(sales_df)
    full_store_ids: pd.Index
    if span_days:
        observed_dates_per_store = work.groupby("Store", observed=True)["date"].nunique()
        full_store_ids = observed_dates_per_store.index[observed_dates_per_store.eq(span_days)]
    else:
        full_store_ids = pd.Index([])
    cohort_label = "full_calendar_coverage_stores"
    seasonal_rows = work.loc[work["Store"].isin(full_store_ids)]
    if seasonal_rows.empty:
        seasonal_rows = work
        cohort_label = "all_observed_stores_fallback_no_full_coverage_store"
    seasonal_rows = seasonal_rows.loc[seasonal_rows["Open"].eq(1)].copy()
    if seasonal_rows.empty:
        month_of_year = _empty_trends()["month_of_year"]
    else:
        seasonal_rows["month_number"] = seasonal_rows["date"].dt.month
        month_of_year = seasonal_rows.groupby("month_number", sort=True, observed=True).agg(
            open_store_days=("Sales", "size"),
            stores_represented=("Store", "nunique"),
            mean_sales_per_open_store_day=("Sales", "mean"),
            median_sales_per_open_store_day=("Sales", "median"),
        ).reset_index()
        month_of_year["month_name"] = month_of_year["month_number"].map(MONTH_NAMES)
        month_of_year["coverage_cohort"] = cohort_label
        month_of_year = month_of_year[
            [
                "month_number",
                "month_name",
                "open_store_days",
                "stores_represented",
                "mean_sales_per_open_store_day",
                "median_sales_per_open_store_day",
                "coverage_cohort",
            ]
        ]

    return {
        "daily": daily,
        "monthly": monthly,
        "weekday": weekday,
        "month_of_year": month_of_year,
    }


def _empty_store_performance() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "Store",
            "StoreType",
            "Assortment",
            "CompetitionDistance",
            "has_competition_info",
            "observed_store_days",
            "distinct_observed_dates",
            "sales_observations",
            "total_sales_revenue",
            "mean_sales_per_observed_store_day",
            "open_store_days",
            "closed_store_days",
            "unknown_open_status_store_days",
            "open_rate",
            "sales_on_open_store_days",
            "mean_sales_per_open_store_day",
            "median_sales_per_open_store_day",
            "date_start",
            "date_end",
            "date_coverage_pct",
            "common_calendar_dates",
            "open_store_days_common_dates",
            "mean_sales_per_open_store_day_common_dates",
            "median_sales_per_open_store_day_common_dates",
        ]
    )


def analyze_store_performance(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return one performance row per store, with coverage-aware denominators.

    Total sales is included as a historical aggregate but is not used for
    ranking. The primary like-for-like measure is mean Sales per open
    store-day on dates observed for every store. Full-history means, counts,
    opening rate, date range, and coverage percentage are also returned. If no
    common date exists, the common-window fields remain missing rather than
    inventing observations.

    Args:
        sales_df: Historical rows with Store, Date, Sales, Open, StoreType, and
            Assortment. CompetitionDistance and the imputation flag are included
            when present.

    Returns:
        One row per store, with recorded totals and per-store means, observed
        open/closed counts, calendar-date coverage, and common-date mean/median
        sales for the like-for-like ranking. Stores with no common-date open day
        have missing means and a zero common-date open-day count.
    """
    _require_columns(sales_df, STORE_REQUIRED_COLUMNS, "analyze_store_performance")
    if sales_df.empty:
        return _empty_store_performance()

    dates = _date_values(sales_df)
    work = sales_df.copy()
    work["Date"] = dates
    optional_columns = [
        column
        for column in ("CompetitionDistance", "has_competition_info")
        if column in work.columns
    ]
    base_aggregations: dict[str, tuple[str, Any]] = {
        "StoreType": ("StoreType", "first"),
        "Assortment": ("Assortment", "first"),
        "observed_store_days": ("Date", "size"),
        "distinct_observed_dates": ("Date", "nunique"),
        "sales_observations": ("Sales", "count"),
        "total_sales_revenue": ("Sales", "sum"),
        "mean_sales_per_observed_store_day": ("Sales", "mean"),
        "open_store_days": ("Open", lambda values: values.eq(1).sum()),
        "closed_store_days": ("Open", lambda values: values.eq(0).sum()),
        "unknown_open_status_store_days": ("Open", lambda values: values.isna().sum()),
        "open_rate": ("Open", "mean"),
        "date_start": ("Date", "min"),
        "date_end": ("Date", "max"),
    }
    for column in optional_columns:
        base_aggregations[column] = (column, "first")
    per_store = work.groupby("Store", sort=True, observed=True).agg(**base_aggregations)

    open_rows = work.loc[work["Open"].eq(1)]
    if not open_rows.empty:
        open_summary = open_rows.groupby("Store", sort=True, observed=True).agg(
            sales_on_open_store_days=("Sales", "sum"),
            mean_sales_per_open_store_day=("Sales", "mean"),
            median_sales_per_open_store_day=("Sales", "median"),
        )
        per_store = per_store.join(open_summary, how="left")
    else:
        per_store["sales_on_open_store_days"] = np.nan
        per_store["mean_sales_per_open_store_day"] = np.nan
        per_store["median_sales_per_open_store_day"] = np.nan
    per_store["sales_on_open_store_days"] = per_store["sales_on_open_store_days"].fillna(0.0)

    start, _, span_days = _date_span(work)
    if span_days:
        per_store["date_coverage_pct"] = (
            per_store["distinct_observed_dates"] / span_days * 100.0
        )
    else:
        per_store["date_coverage_pct"] = np.nan

    # Only dates with a record for every store are used in the like-for-like
    # column. Missing store-days remain absent, not zero sales.
    store_count = int(work["Store"].nunique())
    stores_per_date = work.groupby("Date", observed=True)["Store"].nunique()
    common_dates = stores_per_date.index[stores_per_date.eq(store_count)]
    common_open = work.loc[work["Date"].isin(common_dates) & work["Open"].eq(1)]
    if not common_open.empty:
        common_summary = common_open.groupby("Store", sort=True, observed=True).agg(
            open_store_days_common_dates=("Sales", "size"),
            mean_sales_per_open_store_day_common_dates=("Sales", "mean"),
            median_sales_per_open_store_day_common_dates=("Sales", "median"),
        )
        per_store = per_store.join(common_summary, how="left")
    else:
        per_store["open_store_days_common_dates"] = np.nan
        per_store["mean_sales_per_open_store_day_common_dates"] = np.nan
        per_store["median_sales_per_open_store_day_common_dates"] = np.nan
    per_store["common_calendar_dates"] = int(len(common_dates))
    per_store["open_store_days_common_dates"] = (
        per_store["open_store_days_common_dates"].fillna(0).astype("int64")
    )

    ordered_columns = [
        "Store",
        "StoreType",
        "Assortment",
        *optional_columns,
        "observed_store_days",
        "distinct_observed_dates",
        "sales_observations",
        "total_sales_revenue",
        "mean_sales_per_observed_store_day",
        "open_store_days",
        "closed_store_days",
        "unknown_open_status_store_days",
        "open_rate",
        "sales_on_open_store_days",
        "mean_sales_per_open_store_day",
        "median_sales_per_open_store_day",
        "date_start",
        "date_end",
        "date_coverage_pct",
        "common_calendar_dates",
        "open_store_days_common_dates",
        "mean_sales_per_open_store_day_common_dates",
        "median_sales_per_open_store_day_common_dates",
    ]
    return (
        per_store.reset_index()[ordered_columns]
        .sort_values(
            "mean_sales_per_open_store_day_common_dates",
            ascending=False,
            na_position="last",
        )
        .reset_index(drop=True)
    )


def _store_category_summary(
    store_performance: pd.DataFrame,
    category_column: str,
) -> pd.DataFrame:
    output_columns = [
        category_column,
        "store_count",
        "mean_store_sales_per_open_day",
        "median_store_sales_per_open_day",
        "mean_store_open_rate",
        "mean_date_coverage_pct",
    ]
    if store_performance.empty or category_column not in store_performance.columns:
        return pd.DataFrame(columns=output_columns)

    common_metric = "mean_sales_per_open_store_day_common_dates"
    metric = (
        common_metric
        if common_metric in store_performance and store_performance[common_metric].notna().any()
        else "mean_sales_per_open_store_day"
    )
    result = store_performance.groupby(category_column, dropna=False, observed=True).agg(
        store_count=("Store", "nunique"),
        mean_store_sales_per_open_day=(metric, "mean"),
        median_store_sales_per_open_day=(metric, "median"),
        mean_store_open_rate=("open_rate", "mean"),
        mean_date_coverage_pct=("date_coverage_pct", "mean"),
    )
    return result.reset_index()[output_columns]


def _matched_promotion_comparison(sales_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_columns = [
        "qualifying_store_weekday_groups",
        "qualifying_stores",
        "minimum_open_days_per_promo_state",
        "groups_higher_with_promo",
        "share_groups_higher_with_promo_pct",
        "mean_promo_minus_no_promo_sales",
        "median_promo_minus_no_promo_sales",
    ]
    detail_columns = [
        "Store",
        "weekday_number",
        "no_promo_open_store_days",
        "promo_open_store_days",
        "mean_sales_without_promo",
        "mean_sales_with_promo",
        "promo_minus_no_promo_sales",
    ]
    if sales_df.empty:
        return (
            pd.DataFrame(
                [
                    {
                        "qualifying_store_weekday_groups": 0,
                        "qualifying_stores": 0,
                        "minimum_open_days_per_promo_state": PROMOTION_MATCH_MIN_DAYS,
                        "groups_higher_with_promo": 0,
                        "share_groups_higher_with_promo_pct": np.nan,
                        "mean_promo_minus_no_promo_sales": np.nan,
                        "median_promo_minus_no_promo_sales": np.nan,
                    }
                ],
                columns=summary_columns,
            ),
            pd.DataFrame(columns=detail_columns),
        )

    _require_columns(sales_df, ("Store", "Date", "Sales", "Open", "Promo"), "promotion matching")
    open_rows = sales_df.loc[sales_df["Open"].eq(1), ["Store", "Date", "Sales", "Promo"]].copy()
    if open_rows.empty:
        return (
            pd.DataFrame(
                [
                    {
                        "qualifying_store_weekday_groups": 0,
                        "qualifying_stores": 0,
                        "minimum_open_days_per_promo_state": PROMOTION_MATCH_MIN_DAYS,
                        "groups_higher_with_promo": 0,
                        "share_groups_higher_with_promo_pct": np.nan,
                        "mean_promo_minus_no_promo_sales": np.nan,
                        "median_promo_minus_no_promo_sales": np.nan,
                    }
                ],
                columns=summary_columns,
            ),
            pd.DataFrame(columns=detail_columns),
        )

    open_rows["weekday_number"] = _date_values(open_rows).dt.day_of_week + 1
    means = open_rows.groupby(["Store", "weekday_number", "Promo"], observed=True)["Sales"].mean().unstack("Promo")
    counts = open_rows.groupby(["Store", "weekday_number", "Promo"], observed=True)["Sales"].size().unstack("Promo")
    if 0 not in means.columns or 1 not in means.columns or 0 not in counts.columns or 1 not in counts.columns:
        detail = pd.DataFrame(columns=detail_columns)
    else:
        qualifying = counts[0].ge(PROMOTION_MATCH_MIN_DAYS) & counts[1].ge(PROMOTION_MATCH_MIN_DAYS)
        matched_means = means.loc[qualifying]
        matched_counts = counts.loc[qualifying]
        detail = pd.DataFrame(
            {
                "Store": matched_means.index.get_level_values("Store"),
                "weekday_number": matched_means.index.get_level_values("weekday_number"),
                "no_promo_open_store_days": matched_counts[0].astype("int64").to_numpy(),
                "promo_open_store_days": matched_counts[1].astype("int64").to_numpy(),
                "mean_sales_without_promo": matched_means[0].to_numpy(),
                "mean_sales_with_promo": matched_means[1].to_numpy(),
                "promo_minus_no_promo_sales": (matched_means[1] - matched_means[0]).to_numpy(),
            }
        ).reset_index(drop=True)
        detail = detail[detail_columns]

    differences = detail["promo_minus_no_promo_sales"] if not detail.empty else pd.Series(dtype="float64")
    summary = pd.DataFrame(
        [
            {
                "qualifying_store_weekday_groups": int(len(detail)),
                "qualifying_stores": int(detail["Store"].nunique()) if not detail.empty else 0,
                "minimum_open_days_per_promo_state": PROMOTION_MATCH_MIN_DAYS,
                "groups_higher_with_promo": int(differences.gt(0).sum()),
                "share_groups_higher_with_promo_pct": (
                    float(differences.gt(0).mean() * 100.0) if not detail.empty else np.nan
                ),
                "mean_promo_minus_no_promo_sales": (
                    float(differences.mean()) if not detail.empty else np.nan
                ),
                "median_promo_minus_no_promo_sales": (
                    float(differences.median()) if not detail.empty else np.nan
                ),
            }
        ],
        columns=summary_columns,
    )
    return summary, detail


def _promo2_interval_comparison(sales_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_columns = [
        "promo2_stores_after_start",
        "stores_compared",
        "minimum_open_days_per_interval_group",
        "mean_store_sales_listed_restart_months",
        "mean_store_sales_other_months",
        "mean_store_level_difference",
        "median_store_level_difference",
        "stores_higher_in_listed_restart_months",
        "share_stores_higher_in_listed_restart_months_pct",
    ]
    detail_columns = [
        "Store",
        "open_days_listed_restart_months",
        "open_days_other_months",
        "mean_sales_listed_restart_months",
        "mean_sales_other_months",
        "listed_minus_other_sales",
    ]
    if sales_df.empty:
        summary = pd.DataFrame(
            [
                {
                    "promo2_stores_after_start": 0,
                    "stores_compared": 0,
                    "minimum_open_days_per_interval_group": PROMO2_MATCH_MIN_DAYS,
                    "mean_store_sales_listed_restart_months": np.nan,
                    "mean_store_sales_other_months": np.nan,
                    "mean_store_level_difference": np.nan,
                    "median_store_level_difference": np.nan,
                    "stores_higher_in_listed_restart_months": 0,
                    "share_stores_higher_in_listed_restart_months_pct": np.nan,
                }
            ],
            columns=summary_columns,
        )
        return summary, pd.DataFrame(columns=detail_columns)

    needed = ("Date", "Open", "Sales", "Store", "Promo2", "PromoInterval", "Promo2SinceYear", "Promo2SinceWeek")
    _require_columns(sales_df, needed, "Promo2 interval comparison")
    promo2_open = sales_df.loc[
        sales_df["Promo2"].eq(1) & sales_df["Open"].eq(1),
        ["Store", "Date", "Sales", "PromoInterval", "Promo2SinceYear", "Promo2SinceWeek"],
    ].copy()
    if promo2_open.empty:
        promo2_open["listed_restart_month"] = pd.Series(dtype="bool")
        detail = pd.DataFrame(columns=detail_columns)
        summary = pd.DataFrame(
            [
                {
                    "promo2_stores_after_start": 0,
                    "stores_compared": 0,
                    "minimum_open_days_per_interval_group": PROMO2_MATCH_MIN_DAYS,
                    "mean_store_sales_listed_restart_months": np.nan,
                    "mean_store_sales_other_months": np.nan,
                    "mean_store_level_difference": np.nan,
                    "median_store_level_difference": np.nan,
                    "stores_higher_in_listed_restart_months": 0,
                    "share_stores_higher_in_listed_restart_months_pct": np.nan,
                }
            ],
            columns=summary_columns,
        )
        return summary, detail

    dates = _date_values(promo2_open)
    iso = dates.dt.isocalendar()
    iso_year = iso.year.astype("int64")
    iso_week = iso.week.astype("int64")
    start_year = pd.to_numeric(promo2_open["Promo2SinceYear"], errors="coerce")
    start_week = pd.to_numeric(promo2_open["Promo2SinceWeek"], errors="coerce")
    after_start = start_year.gt(0) & start_week.gt(0) & (
        iso_year.gt(start_year) | (iso_year.eq(start_year) & iso_week.ge(start_week))
    )
    promo2_open = promo2_open.loc[after_start].copy()
    promo2_open["date_month_number"] = dates.loc[after_start].dt.month.to_numpy()
    promo2_open["listed_restart_month"] = False

    # There are only a few PromoInterval strings, so parsing once per distinct
    # value avoids a slow row-wise function over the full historical table.
    for interval in promo2_open["PromoInterval"].dropna().unique():
        month_labels = {part.strip() for part in str(interval).split(",") if part.strip()}
        month_numbers = [month for month, label in MONTH_NAMES.items() if label in month_labels]
        interval_mask = promo2_open["PromoInterval"].eq(interval)
        promo2_open.loc[interval_mask, "listed_restart_month"] = promo2_open.loc[
            interval_mask, "date_month_number"
        ].isin(month_numbers)

    if promo2_open.empty:
        details = pd.DataFrame(columns=detail_columns)
    else:
        grouped = promo2_open.groupby(["Store", "listed_restart_month"], observed=True)
        means = grouped["Sales"].mean().unstack("listed_restart_month")
        counts = grouped["Sales"].size().unstack("listed_restart_month")
        has_both = False in means.columns and True in means.columns and False in counts.columns and True in counts.columns
        if has_both:
            eligible = counts[False].ge(PROMO2_MATCH_MIN_DAYS) & counts[True].ge(PROMO2_MATCH_MIN_DAYS)
            means = means.loc[eligible]
            counts = counts.loc[eligible]
            details = pd.DataFrame(
                {
                    "Store": means.index,
                    "open_days_listed_restart_months": counts[True].astype("int64").to_numpy(),
                    "open_days_other_months": counts[False].astype("int64").to_numpy(),
                    "mean_sales_listed_restart_months": means[True].to_numpy(),
                    "mean_sales_other_months": means[False].to_numpy(),
                    "listed_minus_other_sales": (means[True] - means[False]).to_numpy(),
                }
            ).reset_index(drop=True)
            details = details[detail_columns]
        else:
            details = pd.DataFrame(columns=detail_columns)

    if details.empty:
        summary = pd.DataFrame(
            [
                {
                    "promo2_stores_after_start": int(promo2_open["Store"].nunique()),
                    "stores_compared": 0,
                    "minimum_open_days_per_interval_group": PROMO2_MATCH_MIN_DAYS,
                    "mean_store_sales_listed_restart_months": np.nan,
                    "mean_store_sales_other_months": np.nan,
                    "mean_store_level_difference": np.nan,
                    "median_store_level_difference": np.nan,
                    "stores_higher_in_listed_restart_months": 0,
                    "share_stores_higher_in_listed_restart_months_pct": np.nan,
                }
            ],
            columns=summary_columns,
        )
        return summary, details

    differences = details["listed_minus_other_sales"]
    summary = pd.DataFrame(
        [
            {
                "promo2_stores_after_start": int(promo2_open["Store"].nunique()),
                "stores_compared": int(len(details)),
                "minimum_open_days_per_interval_group": PROMO2_MATCH_MIN_DAYS,
                "mean_store_sales_listed_restart_months": float(
                    details["mean_sales_listed_restart_months"].mean()
                ),
                "mean_store_sales_other_months": float(details["mean_sales_other_months"].mean()),
                "mean_store_level_difference": float(differences.mean()),
                "median_store_level_difference": float(differences.median()),
                "stores_higher_in_listed_restart_months": int(differences.gt(0).sum()),
                "share_stores_higher_in_listed_restart_months_pct": float(
                    differences.gt(0).mean() * 100.0
                ),
            }
        ],
        columns=summary_columns,
    )
    return summary, details


def analyze_promotions(sales_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compare daily Promo and Promo2 patterns without causal claims.

    Returns a dictionary of tables:
      * ``daily_promo`` and ``promo2_membership``: observed counts/open rates,
        total observed sales, plus sales means and medians on open rows.
      * ``matched_store_weekday_summary`` and ``matched_store_weekday_detail``:
        open-day Promo comparisons within Store x weekday, retaining only
        groups with at least 20 observed open days for each Promo state.
      * ``promo2_interval_summary`` and ``promo2_interval_detail``: a within-
        store descriptive comparison after each recorded Promo2 start week,
        contrasting listed restart months with other months, with at least 20
        open rows in each interval group. PromoInterval is not an active-days
        indicator; this is not a causal estimate.

    Args:
        sales_df: Historical rows with daily Promo, Promo2, Store, Date, Open,
            Sales, PromoInterval, Promo2SinceYear, and Promo2SinceWeek.

    Returns:
        A dictionary of six DataFrames with the names described above. Empty
        comparisons are represented by empty detail tables and summary rows
        with zero qualifying groups, rather than fabricated sales effects.
    """
    _require_columns(sales_df, ("Sales", "Open", "Promo", "Promo2"), "analyze_promotions")
    promo_summary = _indicator_summary(sales_df, "Promo")
    promo2_summary = _indicator_summary(sales_df, "Promo2")
    matched_summary, matched_detail = _matched_promotion_comparison(sales_df)
    interval_summary, interval_detail = _promo2_interval_comparison(sales_df)
    return {
        "daily_promo": promo_summary,
        "matched_store_weekday_summary": matched_summary,
        "matched_store_weekday_detail": matched_detail,
        "promo2_membership": promo2_summary,
        "promo2_interval_summary": interval_summary,
        "promo2_interval_detail": interval_detail,
    }


def _competition_analysis(store_performance: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summary_columns = [
        "store_count_with_valid_distance_and_sales",
        "competition_distance_median_m",
        "competition_distance_min_m",
        "competition_distance_max_m",
        "competition_distance_zero_or_negative_store_count",
        "competition_distance_spearman_vs_store_open_day_sales",
        "store_sales_measure",
        "competition_timing_info_available_store_count",
        "competition_timing_info_unavailable_store_count",
    ]
    distance_columns = [
        "distance_quartile",
        "store_count",
        "median_competition_distance_m",
        "mean_store_sales_per_open_day",
        "median_store_sales_per_open_day",
    ]
    if store_performance.empty or "CompetitionDistance" not in store_performance:
        return {
            "summary": pd.DataFrame(columns=summary_columns),
            "distance_quartiles": pd.DataFrame(columns=distance_columns),
        }

    common_metric = "mean_sales_per_open_store_day_common_dates"
    if common_metric in store_performance and store_performance[common_metric].notna().any():
        metric = common_metric
        metric_label = "Mean store-level sales per open store-day on common calendar dates"
    else:
        metric = "mean_sales_per_open_store_day"
        metric_label = "Mean store-level sales per observed open store-day"

    distance = pd.to_numeric(store_performance["CompetitionDistance"], errors="coerce")
    valid = store_performance.loc[distance.gt(0) & store_performance[metric].notna()].copy()
    valid["_distance"] = distance.loc[valid.index]
    correlation = (
        _spearman_correlation(valid["_distance"], valid[metric])
        if len(valid) >= 2
        else np.nan
    )
    flag_available = (
        store_performance["has_competition_info"].eq(1)
        if "has_competition_info" in store_performance
        else pd.Series(False, index=store_performance.index)
    )
    summary = pd.DataFrame(
        [
            {
                "store_count_with_valid_distance_and_sales": int(len(valid)),
                "competition_distance_median_m": (
                    float(valid["_distance"].median()) if not valid.empty else np.nan
                ),
                "competition_distance_min_m": (
                    float(valid["_distance"].min()) if not valid.empty else np.nan
                ),
                "competition_distance_max_m": (
                    float(valid["_distance"].max()) if not valid.empty else np.nan
                ),
                "competition_distance_zero_or_negative_store_count": int(
                    distance.le(0).sum()
                ),
                "competition_distance_spearman_vs_store_open_day_sales": (
                    float(correlation) if pd.notna(correlation) else np.nan
                ),
                "store_sales_measure": metric_label,
                "competition_timing_info_available_store_count": int(flag_available.sum()),
                "competition_timing_info_unavailable_store_count": int((~flag_available).sum()),
            }
        ],
        columns=summary_columns,
    )

    if len(valid) >= 4:
        valid["distance_quartile"] = pd.qcut(
            valid["_distance"], q=4, duplicates="drop"
        ).astype(str)
        distance_quartiles = valid.groupby("distance_quartile", sort=True, observed=True).agg(
            store_count=("Store", "nunique"),
            median_competition_distance_m=("_distance", "median"),
            mean_store_sales_per_open_day=(metric, "mean"),
            median_store_sales_per_open_day=(metric, "median"),
        ).reset_index()
    else:
        distance_quartiles = pd.DataFrame(columns=distance_columns)
    return {
        "summary": summary,
        "distance_quartiles": distance_quartiles[distance_columns],
    }


def _customer_analysis(sales_df: pd.DataFrame) -> dict[str, Any]:
    _require_columns(sales_df, ("Sales", "Customers", "Open"), "customer analysis")
    if sales_df.empty:
        return {
            "total_historical_customer_visits": 0,
            "customer_visit_observations": 0,
            "open_store_days_with_recorded_customers": 0,
            "open_store_days_with_zero_customers": 0,
            "mean_customers_per_open_store_day": None,
            "sales_customers_spearman_on_open_store_days": None,
            "median_sales_per_customer_on_open_days": None,
            "aggregate_sales_per_customer_on_open_days": None,
            "customers_available_at_future_prediction_time": False,
        }

    sales = pd.to_numeric(sales_df["Sales"], errors="raise")
    customers = pd.to_numeric(sales_df["Customers"], errors="raise")
    open_mask = sales_df["Open"].eq(1)
    open_rows = sales_df.loc[open_mask]
    open_sales = sales.loc[open_mask]
    open_customers = customers.loc[open_mask]
    paired = pd.DataFrame({"Sales": open_sales, "Customers": open_customers}).dropna()
    positive_customer_rows = paired.loc[paired["Customers"].gt(0)]
    ratio = positive_customer_rows["Sales"] / positive_customer_rows["Customers"]
    spearman = (
        _spearman_correlation(paired["Sales"], paired["Customers"])
        if len(paired) >= 2
        else np.nan
    )
    total_visits = customers.sum(min_count=1)
    total_sales_for_ratio = positive_customer_rows["Sales"].sum(min_count=1)
    positive_visits = positive_customer_rows["Customers"].sum(min_count=1)
    return {
        "total_historical_customer_visits": 0 if pd.isna(total_visits) else int(total_visits),
        "customer_visit_observations": int(customers.notna().sum()),
        "open_store_days_with_recorded_customers": int(open_customers.notna().sum()),
        "open_store_days_with_zero_customers": int(open_customers.eq(0).sum()),
        "mean_customers_per_open_store_day": (
            None if open_customers.mean() is None or pd.isna(open_customers.mean()) else float(open_customers.mean())
        ),
        "sales_customers_spearman_on_open_store_days": (
            None if pd.isna(spearman) else float(spearman)
        ),
        "median_sales_per_customer_on_open_days": (
            None if ratio.empty else float(ratio.median())
        ),
        "aggregate_sales_per_customer_on_open_days": (
            None
            if pd.isna(positive_visits) or positive_visits == 0 or pd.isna(total_sales_for_ratio)
            else float(total_sales_for_ratio / positive_visits)
        ),
        "customers_available_at_future_prediction_time": False,
    }


def _build_analysis(sales_df: pd.DataFrame) -> dict[str, Any]:
    store_performance = analyze_store_performance(sales_df)
    sales_trends = analyze_sales_trends(sales_df)
    promo = analyze_promotions(sales_df)
    return {
        "kpis": _calculate_kpis(sales_df, store_performance),
        "sales_trends": sales_trends,
        "store_performance": store_performance,
        "store_types": _store_category_summary(store_performance, "StoreType"),
        "assortments": _store_category_summary(store_performance, "Assortment"),
        "promotions": promo,
        "holidays": {
            "state": _indicator_summary(sales_df, "StateHoliday"),
            "school": _indicator_summary(sales_df, "SchoolHoliday"),
        },
        "competition": _competition_analysis(store_performance),
        "customers": _customer_analysis(sales_df),
    }


def _apply_axis_style(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, alpha=0.24, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / filename
    fig.savefig(destination, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return destination


def _format_category_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    return str(value)


def _make_figures(
    sales_df: pd.DataFrame,
    output_dir: Path,
    analysis: dict[str, Any],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    trends = analysis["sales_trends"]
    open_rows = sales_df.loc[sales_df["Open"].eq(1)] if not sales_df.empty else sales_df

    # 1. Sales distribution on open rows only.
    fig, ax = plt.subplots(figsize=(9, 5))
    if not open_rows.empty:
        ax.hist(
            pd.to_numeric(open_rows["Sales"], errors="raise").dropna(),
            bins=50,
            color="#2A6F97",
            edgecolor="white",
            linewidth=0.35,
        )
        ax.axvline(open_rows["Sales"].median(), color="#D1495B", linestyle="--", linewidth=1.5, label="Median")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "No observed open store-days", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Sales distribution on observed open store-days")
    ax.set_xlabel("Sales (dataset units)")
    ax.set_ylabel("Open store-day count")
    _apply_axis_style(ax)
    fig.tight_layout()
    paths["sales_distribution"] = _save_figure(fig, output_dir, "eda_sales_distribution.png")

    # 2. Daily trend and 30-day time-window smoothing; dates with no rows are not filled.
    daily = trends["daily"]
    fig, ax = plt.subplots(figsize=(11, 5))
    if not daily.empty and daily["mean_sales_per_open_store_day"].notna().any():
        daily_dates = pd.to_datetime(daily["date"])
        daily_means = daily["mean_sales_per_open_store_day"]
        ax.plot(daily_dates, daily_means, color="#8ECAE6", linewidth=0.7, alpha=0.65, label="Daily observed mean")
        smoothed = pd.Series(daily_means.to_numpy(), index=daily_dates).rolling("30D", min_periods=1).mean()
        ax.plot(smoothed.index, smoothed.values, color="#023047", linewidth=2.0, label="30-calendar-day rolling mean")
        ax.legend(frameon=False)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    else:
        ax.text(0.5, 0.5, "No observed open store-days", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Historical average sales per open store-day")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (dataset units per open store-day)")
    _apply_axis_style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    paths["sales_trend"] = _save_figure(fig, output_dir, "eda_sales_trend.png")

    # 3. Monthly time series plus same-store-cohort month-of-year seasonality.
    monthly = trends["monthly"]
    seasonal = trends["month_of_year"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))
    ax = axes[0]
    if not monthly.empty:
        x = pd.PeriodIndex(monthly["year_month"], freq="M").to_timestamp()
        ax.plot(x, monthly["mean_sales_per_open_store_day"], marker="o", markersize=3, color="#219EBC")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    else:
        ax.text(0.5, 0.5, "No monthly observations", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Monthly mean on observed open store-days (all available stores)")
    ax.set_xlabel("Year-month")
    ax.set_ylabel("Sales (dataset units per open store-day)")
    _apply_axis_style(ax)

    ax = axes[1]
    if not seasonal.empty:
        ax.plot(
            seasonal["month_number"],
            seasonal["mean_sales_per_open_store_day"],
            marker="o",
            color="#FB8500",
        )
        ax.set_xticks(seasonal["month_number"], seasonal["month_name"])
        cohort = str(seasonal["coverage_cohort"].iloc[0])
        cohort_note = "complete-coverage store cohort" if cohort == "full_calendar_coverage_stores" else "observed-store fallback"
    else:
        ax.text(0.5, 0.5, "No seasonal observations", ha="center", va="center", transform=ax.transAxes)
        cohort_note = "no open-store observations"
    ax.set_title(f"Month-of-year pattern ({cohort_note})")
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("Sales (dataset units per open store-day)")
    _apply_axis_style(ax)
    fig.tight_layout()
    paths["monthly_and_seasonal_sales"] = _save_figure(fig, output_dir, "eda_monthly_seasonal_sales.png")

    # 4. Weekday sales and opening rates kept on separate axes.
    weekday = trends["weekday"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    if not weekday.empty:
        labels = weekday["weekday_name"].tolist()
        axes[0].bar(labels, weekday["mean_sales_per_open_store_day"], color="#219EBC")
        axes[0].set_title("Sales when stores are open")
        axes[0].set_ylabel("Sales (dataset units per open store-day)")
        axes[1].bar(labels, weekday["open_rate"] * 100, color="#8ECAE6")
        axes[1].set_title("Share of observed store-days open")
        axes[1].set_ylabel("Open rate (%)")
        axes[1].set_xlabel("Day of week (Monday–Sunday)")
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No weekday observations", ha="center", va="center", transform=ax.transAxes)
    for ax in axes:
        _apply_axis_style(ax)
    fig.tight_layout()
    paths["weekday_sales"] = _save_figure(fig, output_dir, "eda_weekday_sales.png")

    # 5. Top/bottom stores by common-date open-day mean, not lifetime total.
    store_performance = analysis["store_performance"]
    ranking_metric = (
        "mean_sales_per_open_store_day_common_dates"
        if "mean_sales_per_open_store_day_common_dates" in store_performance
        and store_performance["mean_sales_per_open_store_day_common_dates"].notna().any()
        else "mean_sales_per_open_store_day"
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    ranked = store_performance.dropna(subset=[ranking_metric])
    if not ranked.empty:
        top = ranked.nlargest(10, ranking_metric)
        bottom = ranked.nsmallest(10, ranking_metric)
        selected = pd.concat([bottom, top]).drop_duplicates("Store").sort_values(ranking_metric)
        colors = ["#D1495B" if store in set(bottom["Store"]) else "#2A6F97" for store in selected["Store"]]
        ax.barh(
            [f"Store {store}" for store in selected["Store"]],
            selected[ranking_metric],
            color=colors,
        )
    else:
        ax.text(0.5, 0.5, "No stores can be ranked", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Top and bottom stores by average sales per open store-day")
    ax.set_xlabel("Sales (dataset units per open store-day)")
    ax.set_ylabel("Store (red = bottom; blue = top)")
    _apply_axis_style(ax, axis="x")
    fig.tight_layout()
    paths["store_performance"] = _save_figure(fig, output_dir, "eda_store_performance.png")

    # 6. StoreType and Assortment: compare store-level means so long histories
    # do not give a store extra weight; include category store counts in labels.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, table, category, title in (
        (axes[0], analysis["store_types"], "StoreType", "Store type"),
        (axes[1], analysis["assortments"], "Assortment", "Assortment"),
    ):
        if not table.empty:
            xlabels = [
                f"{_format_category_label(row[category])} (n={int(row['store_count'])})"
                for _, row in table.iterrows()
            ]
            ax.bar(xlabels, table["mean_store_sales_per_open_day"], color="#219EBC")
        else:
            ax.text(0.5, 0.5, "No category data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"Average per-store sales by {title.lower()}")
        ax.set_xlabel(title)
        ax.set_ylabel("Sales (dataset units per open store-day)")
        ax.tick_params(axis="x", rotation=20)
        _apply_axis_style(ax)
    fig.tight_layout()
    paths["store_categories"] = _save_figure(fig, output_dir, "eda_store_type_assortment.png")

    # 7. Daily Promo and Promo2 membership; both panels use open-day means.
    promo = analysis["promotions"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, table_key, flag_name, labels, title in (
        (axes[0], "daily_promo", "Promo", {0: "No daily Promo", 1: "Daily Promo"}, "Daily Promo"),
        (axes[1], "promo2_membership", "Promo2", {0: "No Promo2", 1: "Promo2 member"}, "Promo2 membership"),
    ):
        table = promo[table_key]
        if not table.empty:
            categories = table[flag_name].tolist()
            ax.bar(
                [labels.get(value, _format_category_label(value)) for value in categories],
                table["mean_sales_per_open_store_day"],
                color="#FB8500" if flag_name == "Promo" else "#219EBC",
            )
            for position, (_, row) in enumerate(table.iterrows()):
                if pd.notna(row["mean_sales_per_open_store_day"]):
                    ax.annotate(
                        f"n={int(row['open_store_days']):,}",
                        (position, row["mean_sales_per_open_store_day"]),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                    )
        else:
            ax.text(0.5, 0.5, "No promotion records", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{title}: open-day sales (descriptive)")
        ax.set_ylabel("Sales (dataset units per open store-day)")
        ax.tick_params(axis="x", rotation=12)
        _apply_axis_style(ax)
    fig.suptitle("Promotional sales comparisons are not causal estimates", y=1.02, fontsize=11)
    fig.tight_layout()
    paths["promotion_comparison"] = _save_figure(fig, output_dir, "eda_promotion_comparison.png")

    # 8. Holiday sales (only when open) and opening rate (all observed rows).
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    holiday_tables = (
        (axes[0], analysis["holidays"]["state"], "StateHoliday", "State holiday"),
        (axes[1], analysis["holidays"]["school"], "SchoolHoliday", "School holiday"),
    )
    for ax, table, flag_name, title in holiday_tables:
        if table.empty:
            ax.text(0.5, 0.5, "No holiday observations", ha="center", va="center", transform=ax.transAxes)
            continue
        values = table[flag_name].tolist()
        if flag_name == "StateHoliday":
            labels = {"0": "No holiday", "a": "Public (a)", "b": "Easter (b)", "c": "Christmas (c)"}
            categories = [labels.get(str(value), _format_category_label(value)) for value in values]
        else:
            categories = ["No school holiday" if value == 0 else "School holiday" for value in values]
        positions = np.arange(len(table))
        ax.bar(positions, table["mean_sales_per_open_store_day"], color="#219EBC", label="Mean sales when open")
        ax.set_xticks(positions, categories)
        ax.set_title(f"{title}: sales and opening")
        ax.set_ylabel("Sales (dataset units per open store-day)")
        ax.tick_params(axis="x", rotation=15)
        twin = ax.twinx()
        twin.plot(positions, table["open_rate"] * 100, color="#D1495B", marker="o", linewidth=1.5, label="Open rate")
        twin.set_ylabel("Open rate among observed store-days (%)", color="#D1495B")
        twin.tick_params(axis="y", colors="#D1495B")
        handles_1, labels_1 = ax.get_legend_handles_labels()
        handles_2, labels_2 = twin.get_legend_handles_labels()
        ax.legend(handles_1 + handles_2, labels_1 + labels_2, frameon=False, fontsize=8, loc="best")
        _apply_axis_style(ax)
    fig.tight_layout()
    paths["holiday_comparison"] = _save_figure(fig, output_dir, "eda_holiday_comparison.png")

    # 9. Competition distance vs common-date store mean; log x helps show the
    # wide distance range. Imputed distances remain part of the processed data.
    competition = store_performance
    fig, ax = plt.subplots(figsize=(9, 5))
    if "CompetitionDistance" in competition and not competition.empty:
        metric = ranking_metric
        distance = pd.to_numeric(competition["CompetitionDistance"], errors="coerce")
        mask = distance.gt(0) & competition[metric].notna()
        if mask.any():
            ax.scatter(
                distance.loc[mask],
                competition.loc[mask, metric],
                alpha=0.55,
                s=24,
                color="#2A6F97",
                edgecolors="none",
            )
            rho = _spearman_correlation(distance.loc[mask], competition.loc[mask, metric])
            ax.text(
                0.02,
                0.97,
                f"Store-level Spearman ρ = {rho:.3f}\nn = {int(mask.sum()):,} stores",
                transform=ax.transAxes,
                va="top",
                ha="left",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
            )
            ax.set_xscale("log")
        else:
            ax.text(0.5, 0.5, "No valid distance/sales pairs", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "Competition distance is unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Competition distance and store-level open-day sales")
    ax.set_xlabel("Competition distance (metres; log scale)")
    ax.set_ylabel("Sales (dataset units per open store-day)")
    _apply_axis_style(ax)
    fig.tight_layout()
    paths["competition_distance"] = _save_figure(fig, output_dir, "eda_competition_distance.png")

    # 10. Customer/sales relationship. Customers are historical-only; a hexbin
    # displays a million rows without drawing an opaque scatter cloud.
    fig, ax = plt.subplots(figsize=(8, 6))
    customer_summary = analysis["customers"]
    if not open_rows.empty:
        customer_pairs = open_rows[["Customers", "Sales"]].dropna()
        if not customer_pairs.empty:
            image = ax.hexbin(
                customer_pairs["Customers"],
                customer_pairs["Sales"],
                gridsize=45,
                mincnt=1,
                bins="log",
                cmap="viridis",
            )
            fig.colorbar(image, ax=ax, label="Open store-day count (log scale)")
            correlation = customer_summary["sales_customers_spearman_on_open_store_days"]
            if correlation is not None:
                ax.text(
                    0.02,
                    0.97,
                    f"Spearman ρ = {correlation:.3f}",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
        else:
            ax.text(0.5, 0.5, "No paired customer/sales observations", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(0.5, 0.5, "No observed open store-days", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Historical relationship between Customers and Sales")
    ax.set_xlabel("Customers per observed store-day")
    ax.set_ylabel("Sales (dataset units per observed store-day)")
    ax.text(
        0.5,
        -0.18,
        "Customers is available in historical training data only; it is not a future prediction input.",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )
    _apply_axis_style(ax)
    fig.tight_layout()
    paths["customer_sales"] = _save_figure(fig, output_dir, "eda_customer_sales.png")

    return paths


def generate_figures(
    sales_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    _analysis: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Save a focused, headless-safe set of EDA figures and return their paths.

    Args:
        sales_df: Historical rows with the fields used by the EDA summaries.
        output_dir: Directory where the ten ``eda_*.png`` files are saved.

    Returns:
        A mapping from figure topic to its saved ``Path``. The normal public
        call is ``generate_figures(sales_df, output_dir)``. ``_analysis`` is an
        optional internal optimization used by :func:`run_analytics` to avoid
        calculating the same summaries twice.
    """
    if _analysis is None:
        _analysis = _build_analysis(sales_df)
    return _make_figures(sales_df, Path(output_dir), _analysis)


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _save_csv_tables(analysis: dict[str, Any], analytics_dir: Path) -> dict[str, Path]:
    analytics_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {
        "sales_trends_daily.csv": analysis["sales_trends"]["daily"],
        "sales_trends_monthly.csv": analysis["sales_trends"]["monthly"],
        "sales_trends_weekday.csv": analysis["sales_trends"]["weekday"],
        "sales_trends_month_of_year.csv": analysis["sales_trends"]["month_of_year"],
        "store_performance.csv": analysis["store_performance"],
        "store_type_comparison.csv": analysis["store_types"],
        "assortment_comparison.csv": analysis["assortments"],
        "promotion_daily_promo.csv": analysis["promotions"]["daily_promo"],
        "promotion_matched_store_weekday_summary.csv": analysis["promotions"]["matched_store_weekday_summary"],
        "promotion_matched_store_weekday_detail.csv": analysis["promotions"]["matched_store_weekday_detail"],
        "promotion_promo2_membership.csv": analysis["promotions"]["promo2_membership"],
        "promotion_promo2_interval_summary.csv": analysis["promotions"]["promo2_interval_summary"],
        "promotion_promo2_interval_detail.csv": analysis["promotions"]["promo2_interval_detail"],
        "holiday_state.csv": analysis["holidays"]["state"],
        "holiday_school.csv": analysis["holidays"]["school"],
        "competition_summary.csv": analysis["competition"]["summary"],
        "competition_distance_quartiles.csv": analysis["competition"]["distance_quartiles"],
        "customer_summary.csv": pd.DataFrame([analysis["customers"]]),
    }
    paths: dict[str, Path] = {}
    for filename, table in tables.items():
        destination = analytics_dir / filename
        table.to_csv(destination, index=False)
        paths[filename] = destination

    kpi_path = analytics_dir / "kpis.json"
    kpi_path.write_text(
        json.dumps(_json_safe(analysis["kpis"]), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    paths["kpis.json"] = kpi_path
    return paths


def run_analytics(processed_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Load the processed table, calculate analytics, and write reports/figures.

    Args:
        processed_dir: Folder containing ``train_merged.csv``.
        output_dir: Reports root. Tables are saved under ``output_dir/analytics``
            and PNG figures under ``output_dir/figures``.

    Returns:
        A dictionary containing ``kpis``, ``sales_trends`` (daily/monthly/
        weekday/month-of-year DataFrames), ``store_performance`` (one row per
        store), ``store_types``, ``assortments``, ``promotions`` (named
        DataFrames), ``holidays``, ``competition``, ``customers``, ``figures``
        (figure-name to Path), and ``output_files`` (filename to Path).

    The function reads but never modifies the processed dataset. Importing this
    module is side-effect free; analysis only runs when this function is called.
    """
    sales_df = load_sales_data(processed_dir)
    output_root = Path(output_dir)
    analytics_dir = output_root / "analytics"
    figures_dir = output_root / "figures"
    analytics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    analysis = _build_analysis(sales_df)
    output_files = _save_csv_tables(analysis, analytics_dir)
    figures = generate_figures(sales_df, figures_dir, _analysis=analysis)

    return {
        **analysis,
        "figures": figures,
        "output_files": output_files,
    }
