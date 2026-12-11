from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluate import evaluate_predictions
from src.feature_engineering import MODEL_FEATURES, build_features, build_training_features
from src.predict import generate_test_predictions, predict_sales
from src.train import TRAIN_END, VALIDATION_END, VALIDATION_START, chronological_split, _make_pipeline


def _store_table():
    return pd.DataFrame({
        "Store": [1, 2], "StoreType": ["a", "b"], "Assortment": ["a", "c"],
        "CompetitionDistance": [500.0, np.nan], "CompetitionOpenSinceMonth": [1, np.nan],
        "CompetitionOpenSinceYear": [2010, np.nan], "Promo2": [1, 0],
        "Promo2SinceWeek": [13, np.nan], "Promo2SinceYear": [2010, np.nan],
        "PromoInterval": ["Jan,Apr,Jul,Oct", np.nan],
    })


def _history():
    dates = pd.date_range("2015-05-01", "2015-07-31", freq="D")
    rows = []
    for store in [1, 2]:
        for date in dates:
            rows.append({"Store": store, "Date": date, "Sales": 1000 + store * 10 + date.day,
                         "Customers": 90, "Open": 1})
    return pd.DataFrame(rows)


def _future(history):
    origin = pd.Timestamp(history.Date.max())
    return pd.DataFrame({
        "Id": [30, 10, 20], "Store": [1, 2, 1],
        "Date": [origin + pd.Timedelta(days=i) for i in [1, 2, 3]],
        "Open": [1, 0, 1], "Promo": [0, 1, 1], "StateHoliday": ["0"] * 3,
        "SchoolHoliday": [0, 0, 1], "Sales": [None, None, None],
        "Customers": [None, None, None],
    })


def _fitted_artifact(path, history, stores):
    features = build_training_features(history, stores)
    y = history.Sales.to_numpy(dtype=float)
    pipeline = _make_pipeline("Ridge")
    pipeline.fit(features.loc[:, MODEL_FEATURES], y)
    artifact = path / "selected_model.joblib"
    joblib.dump({"pipeline": pipeline, "feature_columns": MODEL_FEATURES,
                 "selected_model": "Ridge", "forecast_horizon_days": 48}, artifact)
    return artifact


def test_chronological_split_has_fixed_dates_and_test_store_coverage():
    dates = [TRAIN_END, VALIDATION_START, VALIDATION_END]
    train = pd.DataFrame({"Store": [1, 1, 1], "Date": dates, "Sales": [10, 11, 12]})
    test = pd.DataFrame({"Store": [1]})
    development, validation = chronological_split(train, test)
    assert development.Date.max() == TRAIN_END
    assert validation.Date.min() == VALIDATION_START
    assert validation.Date.max() == VALIDATION_END
    assert len(validation) == 2


def test_real_calendar_lag_and_seven_day_window():
    dates = pd.date_range("2015-01-01", "2015-03-01", freq="D")
    history = pd.DataFrame({"Store": 1, "Date": dates, "Sales": np.arange(len(dates))})
    future = pd.DataFrame({"Store": [1], "Date": [pd.Timestamp("2015-03-02")], "Open": [1]})
    features = build_features(history, future, _store_table(), "2015-03-01")
    assert features.loc[0, "Sales_Lag_49"] == 11  # Jan 12, not the 49th available row
    assert features.loc[0, "Sales_Roll7_Lag49"] == 8  # Jan 6--12, calendar window
    assert "Sales" not in features and "Customers" not in features


def test_missing_calendar_day_is_missing_not_a_zero_sale():
    dates = pd.date_range("2015-01-01", "2015-03-01", freq="D")
    history = pd.DataFrame({"Store": 1, "Date": dates, "Sales": np.arange(len(dates))})
    history = history.loc[history.Date.ne(pd.Timestamp("2015-01-12"))]
    future = pd.DataFrame({"Store": [1], "Date": [pd.Timestamp("2015-03-02")], "Open": [1]})
    features = build_features(history, future, _store_table(), "2015-03-01")
    assert np.isnan(features.loc[0, "Sales_Lag_49"])
    # The rolling mean averages the six observed source dates, without inserting
    # a synthetic zero for the absent Jan 12 store-day.
    assert features.loc[0, "Sales_Roll7_Lag49"] == pytest.approx(7.5)


def test_future_actual_sales_changes_cannot_change_same_window_features():
    history = _history()
    future = _future(history)
    before = build_features(history, future, _store_table(), history.Date.max())
    changed = future.copy()
    changed["Sales"] = [1e9, 0, 4e8]
    changed["Customers"] = [999999, 0, 999999]
    after = build_features(history, changed, _store_table(), history.Date.max())
    pd.testing.assert_frame_equal(before, after)
    assert "Sales" not in before and "Customers" not in before


def test_build_features_rejects_future_history_and_unsupported_horizon():
    history = _history()
    future = _future(history)
    too_late = future.iloc[[0]].copy()
    too_late["Date"] = pd.Timestamp(history.Date.max()) + pd.Timedelta(days=49)
    with pytest.raises(ValueError, match="1 to 48"):
        build_features(history, too_late, _store_table(), history.Date.max())
    future_history = pd.concat([history, pd.DataFrame({"Store": [1], "Date": ["2015-08-01"], "Sales": [1]})])
    with pytest.raises(ValueError, match="after forecast_origin"):
        build_features(future_history, future.iloc[[0]], _store_table(), history.Date.max())
    no_metadata = future.iloc[[0]].assign(Store=999)
    with pytest.raises(ValueError, match="no metadata"):
        build_features(history, no_metadata, _store_table(), history.Date.max())
    with pytest.raises(ValueError, match="forecast_origin"):
        build_features(history, future.iloc[[0]], _store_table(), None)


def test_metric_formulas_exclude_zero_only_from_rmspe():
    metrics = evaluate_predictions([0, 2, 4], [1, 1, 6])
    assert metrics["MAE"] == pytest.approx(4 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2))
    assert metrics["RMSPE"] == pytest.approx(50.0)
    assert metrics["n_records"] == 3
    assert metrics["n_zero_actual_excluded_from_RMSPE"] == 1
    with pytest.raises(ValueError, match="identical lengths"):
        evaluate_predictions([1], [1, 2])


def test_saved_model_inference_is_consistent_and_closed_store_is_zero(tmp_path):
    history, stores = _history(), _store_table()
    artifact = _fitted_artifact(tmp_path, history, stores)
    future = _future(history)
    first = predict_sales(artifact, history, future, stores, history.Date.max())
    second = predict_sales(tmp_path, history, future, stores, history.Date.max())
    pd.testing.assert_frame_equal(first, second)
    assert first.loc[first.Id.eq(10), "PredictedSales"].item() == 0
    assert np.isfinite(first.PredictedSales).all()
    assert (first.PredictedSales >= 0).all()
    assert list(first.columns) == ["Store", "Date", "Id", "PredictedSales"]


def test_histogram_boosting_artifact_loads_outside_training_module(tmp_path):
    history, stores = _history(), _store_table()
    features = build_training_features(history, stores)
    pipeline = _make_pipeline("HistGradientBoosting").set_params(model__max_iter=3)
    pipeline.fit(features.loc[:, MODEL_FEATURES], history.Sales.to_numpy(dtype=float))
    artifact = tmp_path / "selected_model.joblib"
    joblib.dump({"pipeline": pipeline, "feature_columns": MODEL_FEATURES}, artifact)
    future = _future(history)
    output = predict_sales(artifact, history, future, stores, history.Date.max())
    assert np.isfinite(output.PredictedSales).all()
    assert output.loc[output.Id.eq(10), "PredictedSales"].item() == 0


def test_submission_coverage_order_and_format(tmp_path):
    history, stores = _history(), _store_table()
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    _fitted_artifact(model_dir, history, stores)
    processed = tmp_path / "processed"
    raw = tmp_path / "raw"
    processed.mkdir()
    raw.mkdir()
    history.assign(DayOfWeek=history.Date.dt.dayofweek + 1, Promo=0,
                   StateHoliday="0", SchoolHoliday=0).to_csv(processed / "train_merged.csv", index=False)
    future = _future(history)
    future[["Id", "Store", "Date", "Open", "Promo", "StateHoliday", "SchoolHoliday"]].to_csv(
        processed / "test_merged.csv", index=False
    )
    stores.to_csv(raw / "store.csv", index=False)
    pd.DataFrame({"Id": [10, 20, 30], "Sales": [0, 0, 0]}).to_csv(raw / "sample_submission.csv", index=False)
    submission = generate_test_predictions(processed, raw, model_dir, tmp_path / "output")
    assert list(submission.columns) == ["Id", "Sales"]
    assert submission.Id.tolist() == [10, 20, 30]
    assert len(submission) == 3 and submission.Sales.notna().all()
    assert submission.loc[submission.Id.eq(10), "Sales"].item() == 0
