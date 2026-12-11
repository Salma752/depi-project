import dash_bootstrap_components as dbc
from plotly.basedatatypes import BaseFigure
from dash import ClientsideFunction, Dash, Input, Output, callback, clientside_callback, dcc, html

import charts as ch
import ml_charts as ml

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Rossmann Sales Dashboard",
)
server = app.server


# ── Small layout helpers ──────────────────────────────────────────────
def kpi_card(label, kpi_id, accent="#1d4ed8"):
    return dbc.Card(
        body=True,
        className="dashboard-card kpi-card h-100",
        style={"borderTopColor": accent},
        children=[
            html.Div(label, className="text-muted small fw-semibold text-uppercase"),
            html.Div(id=kpi_id, className="fs-3 fw-bold mt-1 kpi-value"),
        ],
    )


def static_kpi_card(label, value, accent="#1d4ed8"):
    """KPI card with a fixed value (used for ML results)."""
    return dbc.Card(
        body=True,
        className="dashboard-card kpi-card h-100",
        style={"borderTopColor": accent},
        children=[
            html.Div(label, className="text-muted small fw-semibold text-uppercase"),
            html.Div(value, className="fs-3 fw-bold mt-1 kpi-value"),
        ],
    )


def chart_card(title, fig, question, note=None):
    # `fig` can be a Plotly figure or any Dash component (e.g. html.Img)
    body = (
        dcc.Graph(figure=fig, config={"displayModeBar": False, "responsive": True})
        if isinstance(fig, BaseFigure)
        else fig
    )
    children = [
        html.H6(title, className="fw-bold mb-0"),
        html.Small(question, className="text-muted d-block mb-2"),
        body,
    ]
    if note:
        children.append(html.Small(note, className="text-secondary d-block mt-1 fst-italic"))
    return dbc.Card(body=True, className="dashboard-card h-100", children=children)


def row(*cards):
    return dbc.Row(
        [dbc.Col(card, lg=12 // len(cards)) for card in cards],
        className="g-3 mb-3",
    )


# ── Layout ────────────────────────────────────────────────────────────
filters = dbc.Card(
    body=True,
    className="dashboard-card mb-3",
    children=[
        dbc.Row(
            className="g-3 align-items-center",
            children=[
                dbc.Col(
                    [
                        html.Label("Store Type", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.Dropdown(
                            id="f-store-type",
                            options=[{"label": x, "value": x} for x in ch.STORE_TYPES],
                            multi=True,
                            placeholder="All store types",
                        ),
                    ],
                    md=4,
                ),
                dbc.Col(
                    [
                        html.Label("Assortment", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.Dropdown(
                            id="f-assortment",
                            options=[{"label": x, "value": x} for x in ch.ASSORTMENTS],
                            multi=True,
                            placeholder="All assortments",
                        ),
                    ],
                    md=4,
                ),
                dbc.Col(
                    [
                        html.Label("Date Range", className="form-label small fw-semibold text-muted mb-1"),
                        dcc.DatePickerRange(
                            id="f-date",
                            min_date_allowed=ch.MIN_DATE,
                            max_date_allowed=ch.MAX_DATE,
                            start_date=ch.MIN_DATE,
                            end_date=ch.MAX_DATE,
                            display_format="YYYY-MM-DD",
                        ),
                    ],
                    md=4,
                ),
            ],
        ),
        html.Small(
            "Note: EDA metrics & charts focus on open store days (Open = 1). "
            "The ML Results tab shows the fixed validation window and ignores these filters.",
            className="text-muted d-block mt-2",
        ),
    ],
)

app.layout = dbc.Container(
    fluid=True,
    className="py-3 px-md-4",
    children=[
        dcc.Store(id="kpi-store"),
        html.Div(
            className="hero-banner mb-3 d-flex flex-wrap justify-content-between align-items-center gap-2",
            children=[
                html.Div(
                    children=[
                        html.H2(
                            "ROSSMANN · Store Sales Dashboard",
                            className="fw-bold mb-1",
                        ),
                        html.Div(
                            "Exploratory Data Analysis, Engineered Features & ML Forecasting",
                            className="opacity-75 small",
                        ),
                    ]
                ),
                html.Span(
                    "27 Features · 49-Day Leakage-Safe Lag",
                    className="hero-badge",
                ),
            ],
        ),
        filters,
        row(
            kpi_card("Open Rows", "kpi-rows", "#1d4ed8"),
            kpi_card("Active Stores", "kpi-stores", "#0ea5e9"),
            kpi_card("Mean Sales", "kpi-mean-sales", "#10b981"),
            kpi_card("Promo Share", "kpi-promo-share", "#f59e0b"),
        ),
        dbc.Tabs(
            id="tabs",
            active_tab="overview",
            className="mb-3",
            children=[
                dbc.Tab(label="📊 Overview", tab_id="overview"),
                dbc.Tab(label="🏷️ Promos & Holidays", tab_id="promos"),
                dbc.Tab(label="⏳ Lags & ML Prep", tab_id="lags"),
                dbc.Tab(label="🤖 ML Results", tab_id="ml"),
            ],
        ),
        dcc.Loading(
            type="dot",
            color="#1d4ed8",
            children=html.Div(id="tab-content"),
        ),
    ],
)

FILTERS = [
    Input("f-store-type", "value"),
    Input("f-assortment", "value"),
    Input("f-date", "start_date"),
    Input("f-date", "end_date"),
]


# ── ML tab ────────────────────────────────────────────────────────────
def ml_tab():
    improvement = (ml.BASELINE_RMSPE - ml.SELECTED_RMSPE) / ml.BASELINE_RMSPE
    table = dbc.Table.from_dataframe(
        ml.comparison_table_df(),
        striped=True,
        hover=True,
        size="sm",
        className="mb-0 small",
    )
    return [
        row(
            static_kpi_card("Selected Model", ml.SELECTED_MODEL, "#1d4ed8"),
            static_kpi_card("Validation RMSPE", f"{ml.SELECTED_RMSPE:.2f}%", "#10b981"),
            static_kpi_card("Seasonal Naive RMSPE", f"{ml.BASELINE_RMSPE:.2f}%", "#94a3b8"),
            static_kpi_card("Improvement vs Baseline", f"{improvement:.1%}", "#f59e0b"),
        ),
        row(
            chart_card(
                "Model Comparison",
                table,
                "Same 41,088 chronological validation rows for every model",
                note=(
                    "HistGradientBoosting was selected: its RMSPE is within 5% of the best "
                    "(Random Forest) but it fits ~5x faster, with lower MAE/RMSE."
                ),
            ),
            chart_card(
                "RMSPE by Model",
                ml.rmspe_bar(),
                "How far is each model from the Seasonal Naive baseline?",
            ),
        ),
        row(
            chart_card(
                "Feature Importance",
                ml.feature_importance_component(),
                "Which features does the model rely on most?",
                note="Permutation importance on a validation sample – model reliance, not causal impact.",
            ),
            chart_card(
                "Actual vs Predicted",
                ml.actual_vs_pred_component(),
                "How close are predictions to real sales? (5,000-row sample)",
            ),
        ),
        row(
            chart_card(
                "RMSPE by Actual-Sales Quartile",
                ml.quartile_error_bar(),
                "Where does the model struggle?",
                note="Q1 includes the closed-store rows (zero actuals are excluded from RMSPE, not from MAE).",
            ),
            chart_card(
                "RMSPE: Promo vs No Promo",
                ml.promo_error_bar(),
                "Is the error different on promo days?",
                note="Descriptive error slices, not a causal claim.",
            ),
        ),
        dbc.Alert(
            "Validation window: 2015-06-14 → 2015-07-31 (48 days, 856 stores). "
            "The official test set has no Sales labels, so no test metrics are reported; "
            "the 15% improvement target is met on the development validation window only.",
            color="info",
            className="dashboard-card",
        ),
    ]


# ── Callbacks ─────────────────────────────────────────────────────────
@callback(Output("kpi-store", "data"), *FILTERS)
def update_kpis(store_types, assortments, start_date, end_date):
    data = ch.filter_data(store_types, assortments, [start_date, end_date], open_only=True)
    if data.empty:
        return ["0", "0", "–", "–"]
    promo_share = f"{(data['Promo'] == 1).mean():.0%}" if "Promo" in data.columns else "–"
    return [
        f"{len(data):,}",
        f"{data['Store'].nunique():,}" if "Store" in data.columns else "–",
        f"{data['Sales'].mean():,.0f}",
        promo_share,
    ]


# assets/counter.js animates the 4 KPI values stored in kpi-store
clientside_callback(
    ClientsideFunction(namespace="kpi", function_name="animate"),
    Output("kpi-rows", "data-animated"),
    Input("kpi-store", "data"),
)


@callback(Output("tab-content", "children"), Input("tabs", "active_tab"), *FILTERS)
def render_tab(tab, store_types, assortments, start_date, end_date):
    # ML results are fixed (validation window) – they don't depend on the filters
    if tab == "ml":
        return ml_tab()

    data = ch.filter_data(store_types, assortments, [start_date, end_date], open_only=True)
    if data.empty:
        return dbc.Alert("No rows match these filters.", color="secondary", className="dashboard-card")

    if tab == "overview":
        return [
            row(
                chart_card(
                    "Sales by Day of Week",
                    ch.sales_by_dow_bar(data),
                    "How do sales vary across the week?",
                ),
                chart_card(
                    "Monthly Sales Trend",
                    ch.monthly_sales_line(data),
                    "How does monthly average sales move over time?",
                    note="Keep store coverage gaps (e.g., H2 2014 & partial 2015) in mind when comparing months.",
                ),
            ),
            chart_card(
                "Sales by Store Type",
                ch.store_type_box(data),
                "How does sales distribution differ across store types?",
            ),
        ]

    if tab == "promos":
        return [
            row(
                chart_card(
                    "Promo & Promo2 Impact",
                    ch.promo_comparison_bar(data),
                    "Promo vs IsPromo2Active vs Many_Promos",
                ),
                chart_card(
                    "Calendar & Holiday Flags",
                    ch.calendar_features_bar(data),
                    "IsMonthStart, IsMonthEnd, SchoolHoliday & Weekend",
                ),
            )
        ]

    # tab == "lags"
    missing_lag = f"{data['Sales_Lag_49'].isna().mean():.1%}" if "Sales_Lag_49" in data.columns else "N/A"
    return [
        chart_card(
            "Actual Sales vs Sales_Lag_49",
            ch.lag49_scatter(data),
            f"49-day lag respects the 48-day forecast horizon · Missing in current slice: {missing_lag}",
            note="Zero-sales days are excluded from historical lag calculation to avoid mixing closures with active sales.",
        ),
        dbc.Alert(
            "Model results (RMSPE, feature importance, actual vs predicted) are in the 🤖 ML Results tab.",
            color="info",
            className="dashboard-card",
        ),
    ]


if __name__ == "__main__":
    app.run(debug=True)