from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from analysis import ROOT, _read_csv, load_and_clean


st.set_page_config(
    page_title="Zippto Night Owl",
    layout="wide",
)


def _output_path(filename: str) -> Path:
    output_path = ROOT / "outputs" / filename
    return output_path if output_path.exists() else ROOT / filename


@st.cache_data(show_spinner="Loading and cleaning the order data…")
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned_path = ROOT / "outputs" / "clean_orders.csv"
    if cleaned_path.exists():
        orders = pd.read_csv(cleaned_path, parse_dates=["created_at_ist"])
    else:
        orders, _ = load_and_clean(ROOT)
        assignments = _read_csv(ROOT, "experiment_assignment.csv")
        orders = orders.merge(
            assignments[["customer_id", "experiment_group"]],
            on="customer_id",
            how="left",
            validate="many_to_one",
        )
    experiment_path = _output_path("experiment_summary.csv")
    balance_path = _output_path("experiment_balance.csv")
    experiment = pd.read_csv(experiment_path) if experiment_path.exists() else pd.DataFrame()
    balance = pd.read_csv(balance_path) if balance_path.exists() else pd.DataFrame()
    return orders, experiment, balance


def _currency(value: float) -> str:
    return f"₹{value:,.2f}"


st.title("Zippto Night Owl")
st.caption(
    "Are midnight-to-4 AM orders making or losing money? "
    "All order metrics use cleaned, delivered orders; refunds are linked to their original orders."
)

try:
    orders, experiment, balance = load_dashboard_data()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Could not load the analysis data: {exc}")
    st.info("Run `python analysis.py` from the project folder, then refresh this page.")
    st.stop()

if "experiment_group" not in orders.columns:
    st.error("Experiment assignment is missing from the order data.")
    st.stop()

orders["week_start"] = orders["week_start"].astype(str)
orders["hour_band"] = orders["hour_band"].astype(str)
orders["city"] = orders["city"].astype(str)
orders["experiment_group"] = orders["experiment_group"].fillna("unassigned")

with st.sidebar:
    st.header("Filters")
    since_launch = st.toggle("Since night launch (28 Sep 2026)", value=True)
    city_options = sorted(orders["city"].dropna().unique())
    selected_cities = st.multiselect("City", city_options, default=city_options)
    band_options = ["Night (00-03)", "Day (04-23)"]
    selected_bands = st.multiselect("Hour band", band_options, default=band_options)
    selected_hour_range = st.slider("Order hour range (IST)", 0, 23, (0, 23))
    week_options = sorted(orders["week_start"].dropna().unique())
    selected_week_range = st.select_slider(
        "Week starting range",
        options=week_options,
        value=(week_options[0], week_options[-1]),
    )
    group_options = sorted(orders["experiment_group"].dropna().unique())
    selected_groups = st.multiselect("Experiment group", group_options, default=group_options)

filtered = orders.copy()
if since_launch:
    filtered = filtered.loc[filtered["is_since_launch"].astype(bool)]
filtered = filtered.loc[
    filtered["city"].isin(selected_cities)
    & filtered["hour_band"].isin(selected_bands)
    & filtered["hour"].between(*selected_hour_range)
    & filtered["week_start"].between(*selected_week_range)
    & filtered["experiment_group"].isin(selected_groups)
]

if filtered.empty:
    st.warning("No delivered orders match these filters.")
    st.stop()

filtered["net_gmv"] = filtered["gmv"] + filtered["refund_gmv"]
night_orders = filtered.loc[filtered["is_night"].astype(bool)]
customers_with_night = night_orders.groupby("customer_id")["order_id"].size()
repeat_rate = (
    float(customers_with_night.ge(2).mean()) * 100 if len(customers_with_night) else 0.0
)
order_count = len(filtered)
net_gmv = float(filtered["net_gmv"].sum())
aov = float(filtered["gmv"].mean())
cm_per_order = float(filtered["full_cm"].mean())
on_time_pct = float(filtered["on_time"].astype(bool).mean() * 100)

cards = st.columns(3)
cards[0].metric("Delivered orders", f"{order_count:,}")
cards[1].metric("Net GMV", _currency(net_gmv))
cards[2].metric("AOV (gross GMV)", _currency(aov))
cards = st.columns(3)
cards[0].metric("Contribution / order", _currency(cm_per_order))
cards[1].metric("Night repeat rate", f"{repeat_rate:.1f}%")
cards[2].metric("On-time", f"{on_time_pct:.1f}%")

st.caption(
    "Repeat rate is calculated within the selected filters: among customers with at least one "
    "night order, the share with two or more. Fully loaded contribution margin includes the "
    "night-store allocation described in the report."
)

tab_overview, tab_economics, tab_experiment, tab_drilldown = st.tabs(
    ["Overview", "Unit economics", "Experiment", "Order drill-down"]
)

with tab_overview:
    left, right = st.columns(2)
    with left:
        weekly = (
            filtered.groupby("week_start", as_index=False)
            .agg(orders=("order_id", "size"), net_gmv=("net_gmv", "sum"))
            .sort_values("week_start")
        )
        fig = px.line(
            weekly, x="week_start", y="orders", markers=True,
            title="Delivered orders by week",
            labels={"week_start": "Week starting", "orders": "Orders"},
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        band = (
            filtered.groupby("hour_band", as_index=False)
            .agg(orders=("order_id", "size"), net_gmv=("net_gmv", "sum"))
        )
        fig = px.bar(
            band, x="hour_band", y="orders", color="hour_band",
            title="Night vs day order mix",
            labels={"hour_band": "Hour band", "orders": "Delivered orders"},
        )
        st.plotly_chart(fig, use_container_width=True)

    city = (
        filtered.groupby("city", as_index=False)
        .agg(orders=("order_id", "size"), net_gmv=("net_gmv", "sum"),
             cm_per_order=("full_cm", "mean"))
        .sort_values("net_gmv", ascending=False)
    )
    fig = px.bar(
        city, x="city", y="net_gmv", color="cm_per_order",
        title="Net GMV by city (color = contribution margin/order)",
        labels={"net_gmv": "Net GMV (INR)", "cm_per_order": "CM/order (INR)"},
        color_continuous_scale="RdYlGn",
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_economics:
    city_band = (
        filtered.groupby(["city", "hour_band"], as_index=False)
        .agg(orders=("order_id", "size"),
             gmv=("gmv", "sum"),
             net_gmv=("net_gmv", "sum"),
             cm=("full_cm", "sum"),
             cm_per_order=("full_cm", "mean"),
             on_time_pct=("on_time", lambda values: 100 * values.astype(bool).mean()))
    )
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            city_band, x="city", y="cm_per_order", color="hour_band", barmode="group",
            title="Contribution margin per delivered order",
            labels={"cm_per_order": "CM/order (INR)", "city": "City"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(
            city_band, x="city", y="on_time_pct", color="hour_band", barmode="group",
            title="On-time delivery by city and hour band",
            labels={"on_time_pct": "On-time (%)", "city": "City"},
        )
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        city_band.style.format({
            "gmv": "₹{:,.2f}", "net_gmv": "₹{:,.2f}",
            "cm": "₹{:,.2f}", "cm_per_order": "₹{:,.2f}",
            "on_time_pct": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

with tab_experiment:
    if experiment.empty:
        st.info("Run `python analysis.py` to generate the experiment readout.")
    else:
        st.info(
            "The experiment readout uses the full assigned cohort since launch; "
            "the dashboard filters do not change these intent-to-treat estimates."
        )
        primary = experiment.loc[
            experiment["metric"].isin([
                "night_conversion",
                "night_orders_per_assigned_user",
                "night_aov",
                "night_full_cm_per_assigned_user",
                "night_variable_cm_per_assigned_user",
            ])
        ].copy()
        primary["p_display"] = primary["permutation_p_value"].map(
            lambda value: "<0.001" if value < 0.001 else f"{value:.3f}"
        )
        key_metrics = st.columns(3)
        for column, metric, title, display in [
            (key_metrics[0], "night_conversion", "Night conversion difference", "percentage points"),
            (key_metrics[1], "night_orders_per_assigned_user", "Night orders/user difference", "orders per assigned user"),
            (key_metrics[2], "night_variable_cm_per_assigned_user", "Variable CM/user difference", "INR per assigned user"),
        ]:
            row = primary.loc[primary["metric"].eq(metric)].iloc[0]
            value = float(row["difference_treatment_minus_control"])
            formatted = f"{100 * value:+.2f} pp" if metric == "night_conversion" else (
                f"{value:+.3f} {display}" if metric == "night_orders_per_assigned_user"
                else f"₹{value:,.2f}"
            )
            column.metric(title, formatted)
        st.dataframe(
            primary[[
                "label", "control", "free_delivery",
                "difference_treatment_minus_control", "ci95_low",
                "ci95_high", "p_display",
            ]].style.format({
                "control": "{:.4f}", "free_delivery": "{:.4f}",
                "difference_treatment_minus_control": "{:.4f}",
                "ci95_low": "{:.4f}", "ci95_high": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        weekly_path = _output_path("experiment_weekly.csv")
        if weekly_path.exists():
            weekly_exp = pd.read_csv(weekly_path)
            weekly_long = weekly_exp.melt(
                id_vars=["week_start"],
                value_vars=["control", "free_delivery"],
                var_name="experiment_group",
                value_name="night_orders_per_assigned_user",
            )
            fig = px.line(
                weekly_long, x="week_start", y="night_orders_per_assigned_user",
                color="experiment_group",
                markers=True,
                title="Night orders per assigned user by launch week",
                labels={
                    "night_orders_per_assigned_user": "Orders / assigned user",
                    "week_start": "Week",
                    "experiment_group": "Experiment group",
                },
            )
            st.plotly_chart(fig, use_container_width=True)
        if not balance.empty:
            st.markdown("**Assignment balance checks**")
            st.dataframe(balance, use_container_width=True, hide_index=True)
            st.caption(
                "The experiment uses all assigned customers (intent-to-treat), not only customers "
                "who ordered. Confidence intervals are customer-level bootstrap intervals; p-values "
                "are two-sided permutation tests."
            )

with tab_drilldown:
    grouped = (
        filtered.groupby(
            ["city", "week_start", "hour_band", "experiment_group"], as_index=False
        )
        .agg(orders=("order_id", "size"),
             net_gmv=("net_gmv", "sum"),
             aov=("gmv", "mean"),
             cm_per_order=("full_cm", "mean"),
             on_time_pct=("on_time", lambda values: 100 * values.astype(bool).mean()))
        .sort_values(["week_start", "city", "hour_band"])
    )
    st.subheader("City / week / hour band / experiment group")
    st.dataframe(
        grouped.style.format({
            "net_gmv": "₹{:,.2f}", "aov": "₹{:,.2f}",
            "cm_per_order": "₹{:,.2f}", "on_time_pct": "{:.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Delivered-order detail")
    details = [
        "order_id", "customer_id", "city", "created_at_ist", "hour",
        "hour_band", "week_start", "experiment_group", "gmv", "discount",
        "delivery_fee", "refund_amount", "full_cm", "on_time",
    ]
    st.dataframe(
        filtered[details].sort_values("created_at_ist", ascending=False).head(500),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("The table is capped at the latest 500 matching orders for browser performance.")

st.divider()
report_path = ROOT / "REPORT.md"
if report_path.exists():
    st.markdown("Full methodology, data-quality log, answer table, and CFO memo: **REPORT.md**.")
else:
    st.caption("Generate the report with `python analysis.py`.")
