"""Small unit tests for the reusable EDA / KPI functions."""

from __future__ import annotations

import pandas as pd
import pytest

from src.analytics import (
    analyze_promotions,
    analyze_sales_trends,
    analyze_store_performance,
    calculate_kpis,
    generate_figures,
    load_sales_data,
    run_analytics,
)


@pytest.fixture
def sales_fixture() -> pd.DataFrame:
    """Two stores with observed open/closed days and both Promo states."""
    return pd.DataFrame(
        {
            "Store": [1, 1, 1, 1, 2, 2, 2, 2],
            "DayOfWeek": [1, 2, 3, 1, 1, 2, 3, 1],
            "Date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-08",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-08",
                ]
            ),
            "Sales": [100, 0, 50, 200, 300, 100, 0, 500],
            "Customers": [10, 0, 5, 20, 30, 10, 0, 50],
            "Open": [1, 0, 1, 1, 1, 1, 0, 1],
            "Promo": [0, 0, 1, 1, 0, 0, 1, 1],
            "StateHoliday": ["0"] * 8,
            "SchoolHoliday": [0] * 8,
            "StoreType": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "Assortment": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "CompetitionDistance": [100, 100, 100, 100, 500, 500, 500, 500],
            "CompetitionOpenSinceMonth": [1] * 8,
            "CompetitionOpenSinceYear": [2010] * 8,
            "Promo2": [1, 1, 1, 1, 0, 0, 0, 0],
            "Promo2SinceWeek": [1, 1, 1, 1, 0, 0, 0, 0],
            "Promo2SinceYear": [2020, 2020, 2020, 2020, 0, 0, 0, 0],
            "PromoInterval": ["Jan,Apr,Jul,Oct"] * 4 + ["No Promo2"] * 4,
            "has_competition_info": [1] * 8,
            "has_promo2_info": [1, 1, 1, 1, 0, 0, 0, 0],
        }
    )


def test_kpis_use_observed_and_open_store_day_denominators(sales_fixture: pd.DataFrame) -> None:
    kpis = calculate_kpis(sales_fixture)

    assert kpis["historical_record_count"] == 8
    assert kpis["number_of_stores"] == 2
    assert kpis["calendar_days_observed"] == 4
    assert kpis["calendar_days_in_span_inclusive"] == 8
    assert kpis["unobserved_store_date_pairs_in_calendar_span"] == 8
    assert kpis["total_sales_revenue"] == 1250.0
    assert kpis["average_sales_per_observed_store_day"] == pytest.approx(156.25)
    assert kpis["average_sales_per_open_store_day"] == pytest.approx(1250 / 6)
    assert kpis["open_store_days"] == 6
    assert kpis["closed_store_days"] == 2
    assert kpis["total_historical_customer_visits"] == 125
    assert kpis["duplicate_store_date_rows"] == 0


def test_daily_trends_keep_open_sales_and_observed_counts_separate(
    sales_fixture: pd.DataFrame,
) -> None:
    daily = analyze_sales_trends(sales_fixture)["daily"].set_index("date")

    monday = daily.loc[pd.Timestamp("2024-01-01")]
    assert monday["observed_store_days"] == 2
    assert monday["total_sales_observed_store_days"] == 400
    assert monday["open_store_days"] == 2
    assert monday["mean_sales_per_open_store_day"] == pytest.approx(200)

    tuesday = daily.loc[pd.Timestamp("2024-01-02")]
    assert tuesday["observed_store_days"] == 2
    assert tuesday["open_store_days"] == 1
    assert tuesday["total_sales_observed_store_days"] == 100
    assert tuesday["mean_sales_per_open_store_day"] == pytest.approx(100)


def test_closed_row_sales_are_not_in_open_day_average(sales_fixture: pd.DataFrame) -> None:
    altered = sales_fixture.copy()
    altered.loc[1, "Sales"] = 999  # observed, but Open=0

    kpis = calculate_kpis(altered)
    assert kpis["total_sales_revenue"] == 2249
    assert kpis["average_sales_per_observed_store_day"] == pytest.approx(2249 / 8)
    assert kpis["average_sales_per_open_store_day"] == pytest.approx(1250 / 6)


def test_store_means_rank_by_common_date_open_day_not_total_revenue(
    sales_fixture: pd.DataFrame,
) -> None:
    performance = analyze_store_performance(sales_fixture).set_index("Store")

    assert performance.loc[1, "total_sales_revenue"] == 350
    assert performance.loc[2, "total_sales_revenue"] == 900
    assert performance.loc[1, "mean_sales_per_open_store_day_common_dates"] == pytest.approx(350 / 3)
    assert performance.loc[2, "mean_sales_per_open_store_day_common_dates"] == pytest.approx(300)
    assert performance.loc[1, "open_store_days_common_dates"] == 3
    assert performance.loc[2, "open_store_days_common_dates"] == 3

    kpis = calculate_kpis(sales_fixture)
    assert kpis["top_performing_stores"][0]["store"] == 2
    assert kpis["lowest_performing_stores"][0]["store"] == 1
    assert "common calendar dates" in kpis["store_ranking_basis"]


def test_promotion_means_use_open_days_and_expose_counts(sales_fixture: pd.DataFrame) -> None:
    promotion = analyze_promotions(sales_fixture)
    by_promo = promotion["daily_promo"].set_index("Promo")

    assert by_promo.loc[0, "open_store_days"] == 3
    assert by_promo.loc[0, "total_sales_on_open_store_days"] == 500
    assert by_promo.loc[0, "mean_sales_per_open_store_day"] == pytest.approx(500 / 3)
    assert by_promo.loc[1, "open_store_days"] == 3
    assert by_promo.loc[1, "total_sales_on_open_store_days"] == 750
    assert by_promo.loc[1, "mean_sales_per_open_store_day"] == pytest.approx(250)
    assert by_promo.loc[0, "open_rate"] == pytest.approx(0.75)

    kpis = calculate_kpis(sales_fixture)
    assert kpis["sales_without_promotion"]["total_sales_on_open_store_days"] == 500
    assert kpis["sales_with_promotion"]["total_sales_on_open_store_days"] == 750

    promo2 = promotion["promo2_membership"].set_index("Promo2")
    assert promo2.loc[0, "open_store_days"] == 3
    assert promo2.loc[1, "open_store_days"] == 3
    assert promo2.loc[1, "total_sales_on_open_store_days"] == 350
    # The fixture intentionally has fewer than the 20 open days required for a
    # stable matched Store x weekday and Promo2 interval comparison.
    assert promotion["matched_store_weekday_summary"].iloc[0]["qualifying_store_weekday_groups"] == 0
    assert promotion["promo2_interval_summary"].iloc[0]["stores_compared"] == 0


def test_empty_filtered_data_returns_defined_counts_and_empty_tables(
    sales_fixture: pd.DataFrame,
) -> None:
    empty = sales_fixture.iloc[0:0].copy()

    kpis = calculate_kpis(empty)
    assert kpis["historical_record_count"] == 0
    assert kpis["total_sales_revenue"] == 0
    assert kpis["average_sales_per_observed_store_day"] is None
    assert kpis["average_sales_per_open_store_day"] is None
    assert kpis["date_start"] is None
    assert analyze_sales_trends(empty)["daily"].empty
    assert analyze_store_performance(empty).empty
    assert analyze_promotions(empty)["daily_promo"].empty


def test_load_sales_data_preserves_holiday_category_and_rejects_duplicate_keys(
    sales_fixture: pd.DataFrame,
    tmp_path,
) -> None:
    sales_fixture.to_csv(tmp_path / "train_merged.csv", index=False)
    loaded = load_sales_data(str(tmp_path))
    assert pd.api.types.is_datetime64_any_dtype(loaded["Date"])
    assert str(loaded["StateHoliday"].dtype).startswith("string")
    assert loaded["StateHoliday"].eq("0").all()

    duplicate = pd.concat([sales_fixture, sales_fixture.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(tmp_path / "train_merged.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate Store/Date"):
        load_sales_data(tmp_path)

    missing_column = sales_fixture.drop(columns=["CompetitionOpenSinceYear"])
    missing_column.to_csv(tmp_path / "train_merged.csv", index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_sales_data(tmp_path)


def test_generate_figures_writes_focused_png_set(
    sales_fixture: pd.DataFrame,
    tmp_path,
) -> None:
    figures = generate_figures(sales_fixture, tmp_path)

    expected_names = {
        "eda_sales_distribution.png",
        "eda_sales_trend.png",
        "eda_monthly_seasonal_sales.png",
        "eda_weekday_sales.png",
        "eda_store_performance.png",
        "eda_store_type_assortment.png",
        "eda_promotion_comparison.png",
        "eda_holiday_comparison.png",
        "eda_competition_distance.png",
        "eda_customer_sales.png",
    }
    assert {path.name for path in figures.values()} == expected_names
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures.values())


def test_generate_figures_handles_empty_observations(
    sales_fixture: pd.DataFrame,
    tmp_path,
) -> None:
    figures = generate_figures(sales_fixture.iloc[0:0].copy(), tmp_path)

    assert len(figures) == 10
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures.values())


def test_run_analytics_writes_outputs_from_processed_csv(
    sales_fixture: pd.DataFrame,
    tmp_path,
) -> None:
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    processed_dir.mkdir()
    sales_fixture.to_csv(processed_dir / "train_merged.csv", index=False)

    result = run_analytics(processed_dir, reports_dir)

    assert result["kpis"]["historical_record_count"] == len(sales_fixture)
    assert len(result["figures"]) == 10
    assert (reports_dir / "analytics" / "kpis.json").is_file()
    assert (reports_dir / "analytics" / "sales_trends_daily.csv").is_file()
    assert (reports_dir / "figures" / "eda_sales_distribution.png").is_file()
