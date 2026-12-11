"""Aggregated historical data for the publicly hosted dashboard."""
from functools import reduce
from operator import or_

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import PROJECT_ROOT

DAILY = pd.read_csv(PROJECT_ROOT / "data/daily.csv.gz", parse_dates=["Date"], dtype={"mask": str})
SALES = pd.read_csv(PROJECT_ROOT / "data/sales_bins.csv.gz", parse_dates=["Date"])
LAGS = pd.read_csv(PROJECT_ROOT / "data/lag_bins.csv.gz", parse_dates=["Date"])
STORE_TYPES = sorted(DAILY.StoreType.unique())
ASSORTMENTS = sorted(DAILY.Assortment.unique())
MIN_DATE = DAILY.Date.min().date()
MAX_DATE = DAILY.Date.max().date()
KEYS = ["Date", "StoreType", "Assortment"]
PALETTE = px.colors.qualitative.Plotly


def _style_fig(fig, height=320):
    fig.update_layout(template="plotly_white", height=height, margin=dict(t=26, b=25, l=25, r=20))
    return fig


def filter_data(store_types, assortments, date_range, open_only=True):
    mask = pd.Series(True, index=DAILY.index)
    if store_types:
        mask &= DAILY.StoreType.isin(store_types)
    if assortments:
        mask &= DAILY.Assortment.isin(assortments)
    start, end = date_range
    if start:
        mask &= DAILY.Date.ge(pd.Timestamp(start))
    if end:
        mask &= DAILY.Date.le(pd.Timestamp(end))
    return DAILY.loc[mask]


def kpis(data):
    count = int(data["count"].sum())
    if not count:
        return ["0", "0", "–", "–"]
    stores = reduce(or_, (int(h, 16) for h in data["mask"]), 0).bit_count()
    return [f"{count:,}", f"{stores:,}", f"{data['total'].sum()/count:,.0f}",
            f"{data['PromoCount'].sum()/count:.0%}"]


def lag_missing_share(data):
    return f"{1-data['lagCount'].sum()/data['count'].sum():.1%}"


def monthly_sales_line(data):
    monthly = data.groupby(data.Date.dt.to_period("M"))[["count","total"]].sum().reset_index()
    monthly["Month"] = monthly.Date.astype(str)
    monthly["Mean open-day sales"] = monthly.total / monthly["count"]
    return _style_fig(px.line(monthly, x="Month", y="Mean open-day sales", markers=True))


def sales_by_dow_bar(data):
    days = data.groupby(data.Date.dt.dayofweek)[["count","total"]].sum().reset_index()
    days["Weekday"] = days.Date.map(dict(enumerate(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])))
    days["Mean open-day sales"] = days.total / days["count"]
    return _style_fig(px.bar(days, x="Weekday", y="Mean open-day sales"))


def store_type_box(data):
    bins = SALES.merge(data[KEYS], on=KEYS).groupby(["StoreType","bucket"])["count"].sum().reset_index()
    fig = go.Figure()
    for index, (kind, group) in enumerate(bins.groupby("StoreType")):
        group = group.sort_values("bucket")
        cumulative = group["count"].cumsum()
        def percentile(p):
            return int(group.loc[cumulative.ge(p*cumulative.iloc[-1]),"bucket"].iloc[0]) + 250
        first, median, third = map(percentile,[0.25,0.5,0.75])
        span = 1.5*(third-first)
        populated = group["bucket"] + 250
        visible = populated[populated.between(first-span,third+span)]
        fig.add_trace(go.Box(name=str(kind),q1=[first],median=[median],q3=[third],
                             lowerfence=[visible.min()],upperfence=[visible.max()],
                             marker_color=PALETTE[index % len(PALETTE)],boxpoints=False))
    fig.update_layout(xaxis_title="Store Type",yaxis_title="Sales",showlegend=False)
    return _style_fig(fig,height=340)


def _flag_chart(data, flags):
    total, count = data["total"].sum(), data["count"].sum()
    rows = []
    for column, label in flags:
        n, s = data[column+"Count"].sum(), data[column+"Sales"].sum()
        for name, denominator, sales in [("Flag = 0",count-n,total-s),("Flag = 1",n,s)]:
            if denominator:
                rows.append((label,name,sales/denominator))
    table = pd.DataFrame(rows,columns=["Feature","State","Mean open-day sales"])
    return _style_fig(px.bar(table,x="Feature",y="Mean open-day sales",color="State",barmode="group"))


def promo_comparison_bar(data):
    return _flag_chart(data,[("Promo","Daily Promo"),("Promo2Established","Promo2 established"),
        ("Promo2RenewalMonth","Promo2 renewal month"),("Promo_x_Promo2Established","Daily Promo + established Promo2")])


def calendar_features_bar(data):
    return _flag_chart(data,[(name,name) for name in
        ("IsMonthStart","IsMonthEnd","SchoolHoliday","SchoolHoliday_Weekend")])


def density_chart(counts, x_title, y_title):
    counts = counts.loc[counts["count"].ge(10)]
    if counts.empty:
        return _style_fig(go.Figure().update_layout(title="Too few records for a grouped chart"),height=370)
    grid = counts.pivot(index="y",columns="x",values="count").fillna(0)
    fig = go.Figure(go.Heatmap(x=grid.columns,y=grid.index,z=grid,
        dx=2000,dy=2000,colorscale="Blues",colorbar={"title":"Rows"},
        hovertemplate="%{x} to %{customdata[0]}<br>%{z} rows<extra></extra>"))
    fig.update_traces(hovertemplate="%{x}, %{y}<br>%{z} rows<extra></extra>")
    fig.update_layout(xaxis_title=x_title,yaxis_title=y_title)
    return _style_fig(fig,height=370)


def lag49_scatter(data):
    bins = LAGS.merge(data[KEYS],on=KEYS).groupby(["x","y"],as_index=False)["count"].sum()
    return density_chart(bins,"49-day lag sales (bin start)","Actual sales (bin start)")

