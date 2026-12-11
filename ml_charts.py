"""ML results (A3 report) for the dashboard.

Numbers in COMPARISON / QUARTILES / PROMO_SLICES come from the A3 report
(validation window 2015-06-14 -> 2015-07-31, 41,088 rows).

Feature importance and actual-vs-predicted read the CSVs in ML_DIR when they
exist (so the charts are interactive); otherwise they fall back to the PNG
figures saved in assets/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import get_asset_url, html

from charts import _style_fig

# Folder produced by `python -m src.train` (copy it next to app.py)
ML_DIR = Path("reports/metrics")

SELECTED_MODEL = "HistGradientBoosting"
BASELINE_RMSPE = 47.57
SELECTED_RMSPE = 18.65

COMPARISON = pd.DataFrame(
    [
        ["Seasonal Naive", 0.00, 2165.76, 3217.42, 47.57, 0.239],
        ["Ridge", 3.74, 1587.02, 2144.58, 35.83, 0.662],
        ["Random Forest", 72.44, 777.24, 1144.88, 18.23, 0.904],
        ["HistGradientBoosting", 15.05, 770.74, 1126.16, 18.65, 0.907],
    ],
    columns=["Model", "Fit sec", "MAE", "RMSE", "RMSPE %", "R²"],
)

QUARTILES = pd.DataFrame(
    {
        "Segment": ["Q1 (low)", "Q2", "Q3", "Q4 (high)"],
        "RMSPE %": [33.98, 17.06, 14.18, 14.21],
        "MAE": [404.80, 669.02, 763.94, 1245.22],
    }
)

PROMO_SLICES = pd.DataFrame(
    {
        "Segment": ["No Promo", "Promo"],
        "RMSPE %": [20.29, 16.74],
        "MAE": [594.59, 1017.36],
    }
)


def comparison_table_df() -> pd.DataFrame:
    t = COMPARISON.copy()
    t["Fit sec"] = t["Fit sec"].map("{:.2f}".format)
    t["MAE"] = t["MAE"].map("{:,.0f}".format)
    t["RMSE"] = t["RMSE"].map("{:,.0f}".format)
    t["RMSPE %"] = t["RMSPE %"].map("{:.2f}".format)
    t["R²"] = t["R²"].map("{:.3f}".format)
    return t


def rmspe_bar():
    colors = [
        "#1d4ed8" if m == SELECTED_MODEL else "#94a3b8" for m in COMPARISON["Model"]
    ]
    fig = go.Figure(
        go.Bar(
            x=COMPARISON["Model"],
            y=COMPARISON["RMSPE %"],
            marker_color=colors,
            text=[f"{v:.2f}%" for v in COMPARISON["RMSPE %"]],
            textposition="outside",
        )
    )
    fig.update_yaxes(title="RMSPE (%) – lower is better", range=[0, 55])
    fig.update_layout(showlegend=False)
    return _style_fig(fig, height=320)


def _slice_bar(df: pd.DataFrame, color: str):
    fig = px.bar(
        df,
        x="Segment",
        y="RMSPE %",
        text=df["RMSPE %"].map("{:.2f}%".format),
        hover_data={"MAE": ":,.0f"},
        color_discrete_sequence=[color],
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, df["RMSPE %"].max() * 1.2])
    return _style_fig(fig, height=300)


def quartile_error_bar():
    return _slice_bar(QUARTILES, "#0ea5e9")


def promo_error_bar():
    return _slice_bar(PROMO_SLICES, "#f59e0b")


# ── CSV-backed charts with PNG fallback ──────────────────────────────
def _read_csv(name: str):
    path = ML_DIR / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _find_col(df: pd.DataFrame, candidates):
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return None


def _image(filename: str):
    return html.Img(
        src=get_asset_url(filename),
        style={"width": "100%", "height": "auto"},
        alt=filename,
    )


def feature_importance_component():
    df = _read_csv("feature_importance.csv")
    try:
        if df is not None:
            feat_col = _find_col(df, ["feature", "features", "Feature"]) or next(
                c for c in df.columns if df[c].dtype == object
            )
            val_col = _find_col(
                df, ["importance_mean", "importance", "rmse_increase", "mean_importance"]
            ) or next(
                c for c in df.columns if c != feat_col and pd.api.types.is_numeric_dtype(df[c])
            )
            top = df[[feat_col, val_col]].dropna().nlargest(15, val_col).iloc[::-1]
            fig = px.bar(
                top,
                x=val_col,
                y=feat_col,
                orientation="h",
                color_discrete_sequence=["#1d4ed8"],
                labels={val_col: "Increase in validation RMSE when shuffled", feat_col: ""},
            )
            return _style_fig(fig, height=420)
    except Exception:
        pass
    return _image("ml_feature_importance.png")


def actual_vs_pred_component():
    df = _read_csv("validation_predictions.csv")
    try:
        if df is not None:
            a = _find_col(df, ["Sales", "Actual", "ActualSales", "y_true"])
            p = _find_col(df, ["PredictedSales", "Predicted", "Prediction", "Pred", "y_pred"])
            if a and p:
                sub = df[[a, p]].dropna()
                if len(sub) > 5000:
                    sub = sub.sample(5000, random_state=42)
                fig = px.scatter(
                    sub,
                    x=a,
                    y=p,
                    opacity=0.35,
                    color_discrete_sequence=["#1d4ed8"],
                    labels={a: "Actual sales", p: "Predicted sales"},
                )
                top = float(max(sub[a].max(), sub[p].max()))
                fig.add_trace(
                    go.Scatter(
                        x=[0, top],
                        y=[0, top],
                        mode="lines",
                        line=dict(color="#0f172a", dash="dash", width=1),
                        showlegend=False,
                    )
                )
                fig.update_traces(marker=dict(size=5), selector=dict(mode="markers"))
                return _style_fig(fig, height=420)
    except Exception:
        pass
    return _image("ml_validation_actual_vs_predicted.png")