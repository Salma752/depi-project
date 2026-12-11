import numpy as np
import pandas as pd
import plotly.express as px

DATA_PATH = "train_merged.csv"

PALETTE = ["#1d4ed8", "#0ea5e9", "#f59e0b", "#10b981", "#6366f1", "#ec4899"]


def _style_fig(fig, height=320):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(248,250,252,0.7)",
        margin=dict(t=24, b=24, l=24, r=20),
        height=height,
        font=dict(color="#0f172a", size=12),
        hovermode="closest",
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    return fig


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """يحسب الـ features الجديدة لو مش موجودة بالفعل في الملف."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if "Year" not in df.columns:
        df["Year"] = df["Date"].dt.year
    if "Month" not in df.columns:
        df["Month"] = df["Date"].dt.month
    if "Day" not in df.columns:
        df["Day"] = df["Date"].dt.day
    if "WeekOfYear" not in df.columns:
        df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    if "IsWeekend" not in df.columns and "DayOfWeek" in df.columns:
        df["IsWeekend"] = df["DayOfWeek"].isin([6, 7]).astype("int8")

    # 1. بداية ونهاية الشهر
    if "IsMonthStart" not in df.columns:
        df["IsMonthStart"] = (df["Day"] <= 5).astype("int8")
    if "IsMonthEnd" not in df.columns:
        df["IsMonthEnd"] = (df["Day"] >= 26).astype("int8")

    # 2. إجازة مدرسية في يوم weekend
    if "SchoolHoliday_Weekend" not in df.columns and {"SchoolHoliday", "IsWeekend"}.issubset(df.columns):
        df["SchoolHoliday_Weekend"] = (
            (df["SchoolHoliday"] == 1) & (df["IsWeekend"] == 1)
        ).astype("int8")

    # 3. Promo2 النشط والاجتماع مع Promo
    if "IsPromo2Active" not in df.columns and {"Promo2", "Promo2SinceYear", "Promo2SinceWeek"}.issubset(df.columns):
        started = (df["Promo2"] == 1) & (
            (df["Year"] > df["Promo2SinceYear"])
            | ((df["Year"] == df["Promo2SinceYear"]) & (df["WeekOfYear"] >= df["Promo2SinceWeek"]))
        )
        if "PromoInterval" in df.columns:
            month_map = {
                "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
                "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
            }

            def _parse_months(val):
                if pd.isna(val) or str(val).strip() in ["", "0", "nan", "None"]:
                    return set()
                return {
                    month_map[m.strip()]
                    for m in str(val).split(",")
                    if m.strip() in month_map
                }

            unique_intervals = {val: _parse_months(val) for val in df["PromoInterval"].dropna().unique()}
            in_int = pd.Series(
                [
                    (m in unique_intervals.get(iv, set())) if pd.notna(iv) else False
                    for m, iv in zip(df["Month"], df["PromoInterval"])
                ],
                index=df.index,
            )
            df["IsPromo2Active"] = (started & in_int).astype("int8")
        else:
            df["IsPromo2Active"] = started.astype("int8")

    if "Many_Promos" not in df.columns and {"Promo", "IsPromo2Active"}.issubset(df.columns):
        df["Many_Promos"] = ((df["Promo"] == 1) & (df["IsPromo2Active"] == 1)).astype("int8")

    # 4. مبيعات قبل 49 يوم ومتوسط 7 أيام منتهي قبل 49 يوم (لكل متجر على حدة)
    if {"Store", "Sales"}.issubset(df.columns) and (
        "Sales_Lag_49" not in df.columns or "Sales_Roll7_Lag49" not in df.columns
    ):
        df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
        lag49_list = []
        roll7_list = []

        for _, g in df.groupby("Store", sort=False):
            g_daily = g.set_index("Date").asfreq("D")
            hist_sales = g_daily["Sales"].where(g_daily["Sales"] > 0)
            lag49_daily = hist_sales.shift(49)
            roll7_daily = lag49_daily.rolling(window=7, min_periods=1).mean()

            valid_dates = g["Date"]
            lag49_list.append(lag49_daily.reindex(valid_dates).values)
            roll7_list.append(roll7_daily.reindex(valid_dates).values)

        if "Sales_Lag_49" not in df.columns:
            df["Sales_Lag_49"] = np.concatenate(lag49_list)
        if "Sales_Roll7_Lag49" not in df.columns:
            df["Sales_Roll7_Lag49"] = np.concatenate(roll7_list)

    return df


def load_data() -> pd.DataFrame:
    raw = pd.read_csv(DATA_PATH, dtype={"StateHoliday": str}, low_memory=False)
    return _add_engineered_features(raw)


DF = load_data()

STORE_TYPES = sorted(DF["StoreType"].dropna().unique().tolist()) if "StoreType" in DF.columns else []
ASSORTMENTS = sorted(DF["Assortment"].dropna().unique().tolist()) if "Assortment" in DF.columns else []
MIN_DATE = DF["Date"].min().date()
MAX_DATE = DF["Date"].max().date()


def filter_data(store_types, assortments, date_range, open_only=True) -> pd.DataFrame:
    d = DF
    mask = pd.Series(True, index=d.index)
    if open_only and "Open" in d.columns:
        mask &= d["Open"] == 1
    if store_types and "StoreType" in d.columns:
        mask &= d["StoreType"].isin(store_types)
    if assortments and "Assortment" in d.columns:
        mask &= d["Assortment"].isin(assortments)
    if date_range and len(date_range) == 2 and date_range[0] and date_range[1]:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        mask &= (d["Date"] >= start_dt) & (d["Date"] <= end_dt)
    return d.loc[mask]


# ── Charts ────────────────────────────────────────────────────────────
def monthly_sales_line(df: pd.DataFrame):
    monthly = df.set_index("Date")["Sales"].resample("ME").mean().reset_index()
    fig = px.line(
        monthly,
        x="Date",
        y="Sales",
        markers=True,
        labels={"Sales": "Avg Daily Sales", "Date": "Month"},
        color_discrete_sequence=["#1d4ed8"],
    )
    fig.update_traces(line=dict(width=3), marker=dict(size=7, color="#0ea5e9"))
    return _style_fig(fig, height=320)


def sales_by_dow_bar(df: pd.DataFrame):
    dow_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    g = df.groupby("DayOfWeek", as_index=False)["Sales"].mean()
    g["DayName"] = g["DayOfWeek"].map(dow_map).fillna(g["DayOfWeek"].astype(str))
    fig = px.bar(
        g,
        x="DayName",
        y="Sales",
        color="DayName",
        category_orders={"DayName": order},
        color_discrete_sequence=PALETTE,
        labels={"Sales": "Avg Sales", "DayName": "Day of Week"},
    )
    fig.update_layout(showlegend=False)
    return _style_fig(fig, height=320)


def store_type_box(df: pd.DataFrame):
    sample = df.sample(min(len(df), 50000), random_state=42) if len(df) > 50000 else df
    fig = px.box(
        sample,
        x="StoreType",
        y="Sales",
        color="StoreType",
        color_discrete_sequence=PALETTE,
        labels={"Sales": "Sales", "StoreType": "Store Type"},
    )
    fig.update_layout(showlegend=False)
    return _style_fig(fig, height=340)


def promo_comparison_bar(df: pd.DataFrame):
    rows = []
    for col, label in [
        ("Promo", "Promo"),
        ("IsPromo2Active", "Promo2Active"),
        ("Many_Promos", "Many_Promos"),
    ]:
        if col in df.columns:
            for val, grp in df.groupby(col):
                rows.append({
                    "Feature": label,
                    "State": f"Flag = {int(val)}",
                    "AvgSales": grp["Sales"].mean(),
                })
    comp = pd.DataFrame(rows)
    fig = px.bar(
        comp,
        x="Feature",
        y="AvgSales",
        color="State",
        barmode="group",
        color_discrete_sequence=["#94a3b8", "#f59e0b"],
        labels={"AvgSales": "Avg Sales"},
    )
    return _style_fig(fig, height=320)


def calendar_features_bar(df: pd.DataFrame):
    cols = [c for c in ["IsMonthStart", "IsMonthEnd", "SchoolHoliday", "SchoolHoliday_Weekend"] if c in df.columns]
    rows = []
    for c in cols:
        m1 = df.loc[df[c] == 1, "Sales"].mean()
        m0 = df.loc[df[c] == 0, "Sales"].mean()
        rows.append({"Feature": c, "Flag = 1": m1, "Flag = 0": m0})
    melted = pd.DataFrame(rows).melt(id_vars="Feature", var_name="State", value_name="AvgSales")
    fig = px.bar(
        melted,
        x="Feature",
        y="AvgSales",
        color="State",
        barmode="group",
        color_discrete_sequence=["#1d4ed8", "#38bdf8"],
        labels={"AvgSales": "Avg Sales"},
    )
    return _style_fig(fig, height=320)


def lag49_scatter(df: pd.DataFrame):
    needed = ["Sales", "Sales_Lag_49"]
    if not set(needed).issubset(df.columns):
        return _style_fig(px.bar(title="Sales_Lag_49 not available"), height=340)
    sub = df[needed].dropna()
    if len(sub) > 15000:
        sub = sub.sample(15000, random_state=42)
    fig = px.scatter(
        sub,
        x="Sales_Lag_49",
        y="Sales",
        opacity=0.35,
        color_discrete_sequence=["#1d4ed8"],
        labels={"Sales_Lag_49": "Sales Lag 49", "Sales": "Actual Sales"},
    )
    fig.update_traces(marker=dict(size=6))
    return _style_fig(fig, height=340)