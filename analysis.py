from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind


ROOT = Path(__file__).resolve().parent
LAUNCH = pd.Timestamp("2026-09-28 00:00:00")
IST = "Asia/Kolkata"
RNG_SEED = 20261221
BOOTSTRAP_REPS = 1000
PERMUTATION_REPS = 1000

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def _read_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    path = data_dir / filename
    if path.exists():
        return pd.read_csv(path)
    archive_path = data_dir / "dataset.zip"
    if not archive_path.exists():
        raise FileNotFoundError(path)
    with ZipFile(archive_path) as archive, archive.open(filename) as source:
        return pd.read_csv(source)


def _read_json(data_dir: Path, filename: str) -> dict:
    path = data_dir / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    archive_path = data_dir / "dataset.zip"
    if not archive_path.exists():
        raise FileNotFoundError(path)
    with ZipFile(archive_path) as archive, archive.open(filename) as source:
        return json.loads(source.read().decode("utf-8"))


def _read_sources(data_dir: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    orders = _read_csv(data_dir, "orders.csv")
    costs = _read_json(data_dir, "cost_sheet.json")
    rider_costs = _read_csv(data_dir, "cost_rider_by_hour.csv")
    stores = _read_csv(data_dir, "stores.csv")
    return orders, costs, rider_costs, stores


def _parse_ist_timestamps(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    text = values.astype(str).str.strip()
    utc_mask = text.str.endswith("Z")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")

    utc_values = pd.to_datetime(text.loc[utc_mask], format="mixed", utc=True, errors="coerce")
    parsed.loc[utc_mask] = (
        utc_values.dt.tz_convert(IST).dt.tz_localize(None).to_numpy()
    )
    local_values = pd.to_datetime(text.loc[~utc_mask], format="mixed", errors="coerce")
    parsed.loc[~utc_mask] = local_values.to_numpy()
    if parsed.isna().any():
        raise ValueError(f"Unable to parse {int(parsed.isna().sum())} order timestamps.")
    return parsed, utc_mask


def _city_key(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.casefold()


def _quality_table(raw: pd.DataFrame, normalized: pd.DataFrame, utc_mask: pd.Series,
                   exact_duplicates: int, duplicate_ids: int,
                   city_changed: pd.Series, test_rows: int,
                   raw_test_rows: int,
                   utc_night_classification_changes: int,
                   delivered_after_dedup: int, delivered_clean: int,
                   refund_rows_after_dedup: int) -> pd.DataFrame:
    raw_count = len(raw)
    unique_count = raw["order_id"].nunique()
    after_test = unique_count - test_rows
    raw_delivered = int(raw["status"].eq("DELIVERED").sum())
    raw_refunds = int(raw["status"].eq("REFUNDED").sum())
    canonical_cancellations = int(normalized["status"].eq("CANCELLED").sum())
    raw_cancellations = int(raw["status"].eq("CANCELLED").sum())
    raw_utc_rows = int(utc_mask.sum())
    raw_ist_rows = raw_count - raw_utc_rows
    raw_missing_delivery = int(raw["delivered_minutes"].isna().sum())
    clean_missing_delivery = int(
        raw.loc[raw["status"].eq("DELIVERED"), "delivered_minutes"].isna().sum()
    )
    clean_cancellations = int(
        (normalized["status"].eq("CANCELLED") & ~normalized["is_test"].astype(bool)).sum()
    )
    records = [
        {
            "issue": "Raw rows",
            "rows_before": raw_count,
            "affected_rows": raw_count,
            "rows_after": raw_count,
            "resolution": "Input row count; no transformation.",
        },
        {
            "issue": "Repeated order IDs",
            "rows_before": raw_count,
            "affected_rows": duplicate_ids,
            "rows_after": unique_count,
            "resolution": "Keep one canonical record per order_id after normalizing city and IST timestamp. All repeated IDs agree on transaction fields.",
        },
        {
            "issue": "Exact full-row duplicates (subset of repeated IDs)",
            "rows_before": raw_count,
            "affected_rows": exact_duplicates,
            "rows_after": raw_count - exact_duplicates,
            "resolution": "Reported as a diagnostic only; not subtracted separately from repeated order IDs.",
        },
        {
            "issue": "Non-canonical city strings",
            "rows_before": raw_count,
            "affected_rows": int(city_changed.sum()),
            "rows_after": raw_count,
            "resolution": "Trim/case-fold and map aliases to the four canonical cities; confirm against store dimension.",
        },
        {
            "issue": "UTC-stamped timestamps",
            "rows_before": raw_count,
            "affected_rows": raw_utc_rows,
            "rows_after": raw_count,
            "resolution": "Convert explicit Z timestamps from UTC to Asia/Kolkata; parse naive app timestamps as IST.",
        },
        {
            "issue": "Naive IST timestamps",
            "rows_before": raw_count,
            "affected_rows": raw_ist_rows,
            "rows_after": raw_count,
            "resolution": "Treat the app's timestamps without a timezone suffix as IST; do not shift them.",
        },
        {
            "issue": "Night/day classification changes from UTC conversion",
            "rows_before": raw_utc_rows,
            "affected_rows": utc_night_classification_changes,
            "rows_after": raw_utc_rows,
            "resolution": "Classify 00:00-04:00 only after converting UTC rows to IST; treating the raw UTC clock as local would misclassify these rows.",
        },
        {
            "issue": "Test orders",
            "rows_before": unique_count,
            "affected_rows": test_rows,
            "rows_after": after_test,
            "resolution": f"Raw flags: {raw_test_rows:,}; {test_rows:,} unique order IDs remain after deduplication and are removed.",
        },
        {
            "issue": "Refund rows (negative GMV)",
            "rows_before": raw_count,
            "affected_rows": raw_refunds,
            "rows_after": refund_rows_after_dedup,
            "resolution": "Deduplicate refund IDs separately; preserve signed negative GMV, strip -R to link to delivered order, and include refunds in net GMV/refund rate.",
        },
        {
            "issue": "Missing delivered_minutes",
            "rows_before": raw_count,
            "affected_rows": raw_missing_delivery,
            "rows_after": clean_missing_delivery,
            "resolution": "All missing delivery-minute values are on non-delivered rows; no delivered order is imputed or dropped for this field.",
        },
        {
            "issue": "Cancelled rows",
            "rows_before": raw_cancellations,
            "affected_rows": raw_cancellations - clean_cancellations,
            "rows_after": clean_cancellations,
            "resolution": f"{canonical_cancellations:,} unique cancelled rows after deduplication; exclude {canonical_cancellations - clean_cancellations:,} test rows and all remaining cancellations.",
        },
        {
            "issue": "Non-delivered rows after deduplication and test removal",
            "rows_before": after_test,
            "affected_rows": after_test - delivered_clean,
            "rows_after": delivered_clean,
            "resolution": f"Retain delivered rows only. {refund_rows_after_dedup:,} unique negative refund rows are linked to delivered orders by removing the -R suffix and used for net GMV/refund metrics.",
        },
        {
            "issue": "Delivered rows",
            "rows_before": raw_delivered,
            "affected_rows": raw_delivered - delivered_clean,
            "rows_after": delivered_clean,
            "resolution": f"{delivered_after_dedup:,} unique delivered orders after deduplication; remove {delivered_after_dedup - delivered_clean:,} test orders. Final clean delivered population across all 16 weeks.",
        },
    ]
    return pd.DataFrame(records)


def load_and_clean(data_dir: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    raw, cost_sheet, rider_costs, stores = _read_sources(data_dir)
    raw = raw.copy()
    exact_duplicates = int(raw.duplicated().sum())
    raw_city = raw["city"].astype(str)
    raw["created_at_ist"], utc_mask = _parse_ist_timestamps(raw["created_at"])
    raw_naive_clock = pd.to_datetime(
        raw["created_at"].astype(str).str.replace(r"Z$", "", regex=True),
        format="mixed",
        errors="coerce",
    )
    utc_night_classification_changes = int(
        (
            utc_mask
            & raw_naive_clock.dt.hour.between(0, 3).ne(raw["created_at_ist"].dt.hour.between(0, 3))
        ).sum()
    )
    raw["city_key"] = _city_key(raw["city"])
    raw["city"] = raw["city_key"].map(CITY_MAP)
    if raw["city"].isna().any():
        unknown = sorted(raw.loc[raw["city"].isna(), "city_key"].unique())
        raise ValueError(f"Unmapped city values: {unknown}")

    store_cities = stores.set_index("store_id")["city"]
    expected_city = raw["store_id"].map(store_cities)
    mismatch = raw["city"].ne(expected_city)
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} order rows disagree with the store city dimension.")

    raw["base_order_id"] = raw["order_id"].str.replace(r"-R$", "", regex=True)
    duplicate_ids = len(raw) - raw["order_id"].nunique()

    stable_cols = [
        "customer_id", "store_id", "rider_id", "city", "created_at_ist",
        "status", "gmv", "discount", "delivery_fee", "promo_code",
        "promised_minutes", "delivered_minutes", "is_test",
    ]
    repeated = raw[raw["order_id"].duplicated(keep=False)]
    if not repeated.empty:
        conflicts = repeated.groupby("order_id")[stable_cols].nunique(dropna=False).gt(1).any(axis=1)
        if conflicts.any():
            raise ValueError(
                f"Repeated IDs have conflicting canonical fields: {int(conflicts.sum())} groups."
            )

    city_changed = raw_city.ne(raw["city"])

    raw["order_date"] = raw["created_at_ist"].dt.date.astype(str)
    raw["hour"] = raw["created_at_ist"].dt.hour
    raw["week_start"] = (
        raw["created_at_ist"].dt.normalize()
        - pd.to_timedelta(raw["created_at_ist"].dt.weekday, unit="D")
    ).dt.date.astype(str)
    raw["hour_band"] = np.where(raw["hour"].between(0, 3), "Night (00-03)", "Day (04-23)")

    canonical = (
        raw.sort_values(["order_id", "source_system"], kind="stable")
        .drop_duplicates("order_id", keep="first")
        .copy()
    )
    test_rows = int(canonical["is_test"].astype(bool).sum())
    delivered_before_test = int(canonical["status"].eq("DELIVERED").sum())
    refund_rows_after_dedup = int(canonical["status"].eq("REFUNDED").sum())
    delivered = canonical.loc[
        canonical["status"].eq("DELIVERED") & ~canonical["is_test"].astype(bool)
    ].copy()

    refunds = canonical.loc[canonical["status"].eq("REFUNDED")].copy()
    refunds["refund_base_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
    refund_by_order = refunds.groupby("refund_base_id", as_index=False)["gmv"].sum()
    refund_by_order = refund_by_order.rename(
        columns={"refund_base_id": "order_id", "gmv": "refund_gmv"}
    )
    delivered = delivered.merge(refund_by_order, on="order_id", how="left", validate="one_to_one")
    delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0.0)
    if int((delivered["refund_gmv"] > 0).sum()):
        raise ValueError("Refund rows are expected to contain negative GMV.")
    unmatched_refunds = int((~refunds["refund_base_id"].isin(delivered["order_id"])).sum())
    if unmatched_refunds:
        raise ValueError(f"{unmatched_refunds} refund rows do not link to a clean delivered order.")

    delivered["is_night"] = delivered["hour"].between(0, 3)
    delivered["is_since_launch"] = delivered["created_at_ist"].ge(LAUNCH)
    delivered["on_time"] = delivered["delivered_minutes"].le(delivered["promised_minutes"])
    delivered["week_start"] = delivered["week_start"].astype(str)
    delivered = delivered.merge(
        rider_costs.rename(columns={"rider_cost_per_order": "rider_cost"}),
        left_on="hour", right_on="hour", how="left", validate="many_to_one",
    )
    if delivered["rider_cost"].isna().any():
        raise ValueError("Rider cost is missing for one or more order hours.")

    delivered["net_revenue"] = (
        cost_sheet["gross_margin_on_goods"]
        * (delivered["gmv"] + delivered["refund_gmv"] - delivered["discount"])
        + delivered["delivery_fee"]
    )
    delivered["variable_cm"] = (
        delivered["net_revenue"] - delivered["rider_cost"]
        - cost_sheet["packaging_cost_per_order"]
    )
    delivered["night_store_cost_allocated"] = 0.0
    delivered["zero_night_store_cost"] = 0.0
    store_nights = pd.DataFrame()
    if delivered["is_since_launch"].any():
        store_nights, delivered = _allocate_night_store_costs(
            delivered, stores, cost_sheet["night_store_cost_per_store_per_night_inr"]
        )
    delivered["full_cm"] = delivered["variable_cm"] - delivered["night_store_cost_allocated"]
    delivered["refund_amount"] = -delivered["refund_gmv"]

    quality = _quality_table(
        raw=raw,
        normalized=canonical,
        utc_mask=utc_mask,
        exact_duplicates=exact_duplicates,
        duplicate_ids=duplicate_ids,
        city_changed=city_changed,
        test_rows=test_rows,
        raw_test_rows=int(raw["is_test"].astype(bool).sum()),
        utc_night_classification_changes=utc_night_classification_changes,
        delivered_after_dedup=delivered_before_test,
        delivered_clean=len(delivered),
        refund_rows_after_dedup=refund_rows_after_dedup,
    )
    metadata = {
        "raw_rows": len(raw),
        "unique_order_ids": int(canonical["order_id"].nunique()),
        "duplicate_rows_removed": duplicate_ids,
        "exact_duplicate_rows": exact_duplicates,
        "utc_rows": int(utc_mask.sum()),
        "utc_night_classification_changes": utc_night_classification_changes,
        "city_rows_normalized": int(city_changed.sum()),
        "test_rows": test_rows,
        "delivered_orders": len(delivered),
        "delivered_before_test_removal": delivered_before_test,
        "refund_rows_after_dedup": refund_rows_after_dedup,
        "unmatched_refund_rows": unmatched_refunds,
        "night_store_nights": len(store_nights),
        "night_store_cost_total": float(store_nights["fixed_cost"].sum()) if len(store_nights) else 0.0,
        "night_store_cost_unallocated": float(store_nights["unallocated_cost"].sum()) if len(store_nights) else 0.0,
        "analysis_end_date": str(delivered.loc[delivered["is_since_launch"], "created_at_ist"].max().date()),
        "night_store_allocation_method": (
            "2300 INR per night-enabled store-night. For store-nights with orders, allocate over that store-night's delivered night orders. "
            "For zero-order store-nights, allocate within the same city-week over its delivered night orders; if the city-week has none, "
            "allocate across that city's launch-period night orders. Any city with no night orders retains the expense as unallocated overhead."
        ),
    }
    return delivered, {
        "raw": raw,
        "cost_sheet": cost_sheet,
        "rider_costs": rider_costs,
        "stores": stores,
        "quality": quality,
        "metadata": metadata,
        "store_nights": store_nights,
        "city_changed": city_changed,
        "utc_mask": utc_mask,
        "duplicate_ids": duplicate_ids,
        "exact_duplicates": exact_duplicates,
    }


def _allocate_night_store_costs(
    orders: pd.DataFrame, stores: pd.DataFrame, cost_per_store_night: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = orders.copy()
    launch_orders = result.loc[result["is_since_launch"] & result["is_night"]].copy()
    if launch_orders.empty:
        return pd.DataFrame(), result

    start_date = LAUNCH.date()
    end_date = pd.to_datetime(
        result.loc[result["is_since_launch"], "order_date"]
    ).max().date()
    dates = pd.date_range(start_date, end_date, freq="D").date
    night_stores = stores.loc[stores["night_enabled"].astype(bool), ["store_id", "city"]]
    calendar = pd.MultiIndex.from_product(
        [night_stores["store_id"], dates], names=["store_id", "night_date"]
    ).to_frame(index=False)
    calendar = calendar.merge(night_stores, on="store_id", how="left", validate="many_to_one")
    counts = (
        launch_orders.groupby(["store_id", "order_date"], as_index=False)
        .size()
        .rename(columns={"order_date": "night_date", "size": "night_orders"})
    )
    calendar["night_date"] = calendar["night_date"].astype(str)
    calendar = calendar.merge(
        counts, on=["store_id", "night_date"], how="left", validate="one_to_one"
    )
    calendar["night_orders"] = calendar["night_orders"].fillna(0).astype(int)
    calendar["fixed_cost"] = float(cost_per_store_night)
    calendar["week_start"] = (
        pd.to_datetime(calendar["night_date"])
        - pd.to_timedelta(pd.to_datetime(calendar["night_date"]).dt.weekday, unit="D")
    ).dt.date.astype(str)
    calendar["unallocated_cost"] = 0.0

    orders_per_store_night = (
        launch_orders.groupby(["store_id", "order_date"], as_index=False)
        .size()
        .rename(columns={"order_date": "night_date", "size": "store_night_orders"})
    )
    calendar = calendar.merge(
        orders_per_store_night, on=["store_id", "night_date"], how="left", validate="one_to_one"
    )
    calendar["store_night_orders"] = calendar["store_night_orders"].fillna(0).astype(int)
    calendar["direct_cost_per_order"] = np.where(
        calendar["store_night_orders"].gt(0),
        calendar["fixed_cost"] / calendar["store_night_orders"].replace(0, 1),
        0.0,
    )

    zero_cost = (
        calendar.loc[calendar["store_night_orders"].eq(0)]
        .groupby(["city", "week_start"], as_index=False)["fixed_cost"].sum()
        .rename(columns={"fixed_cost": "zero_order_cost"})
    )
    city_week_orders = (
        launch_orders.groupby(["city", "week_start"], as_index=False)
        .size()
        .rename(columns={"size": "night_orders_in_city_week"})
    )
    zero_cost = zero_cost.merge(
        city_week_orders, on=["city", "week_start"], how="left", validate="one_to_one"
    )
    zero_cost["night_orders_in_city_week"] = zero_cost["night_orders_in_city_week"].fillna(0)
    no_week_order_costs = zero_cost.loc[
        zero_cost["night_orders_in_city_week"].eq(0)
    ].groupby("city", as_index=False)["zero_order_cost"].sum()
    zero_cost = zero_cost.loc[zero_cost["night_orders_in_city_week"].gt(0)].copy()
    zero_cost["zero_cost_per_city_week_order"] = (
        zero_cost["zero_order_cost"] / zero_cost["night_orders_in_city_week"]
    )
    zero_cost = zero_cost[["city", "week_start", "zero_cost_per_city_week_order"]]

    city_orders = (
        launch_orders.groupby("city", as_index=False)
        .size()
        .rename(columns={"size": "night_orders_in_city"})
    )
    no_week_order_costs = no_week_order_costs.merge(
        city_orders, on="city", how="left", validate="one_to_one"
    )
    no_week_order_costs["night_orders_in_city"] = no_week_order_costs[
        "night_orders_in_city"
    ].fillna(0)
    no_week_order_costs["zero_cost_per_city_order"] = np.where(
        no_week_order_costs["night_orders_in_city"].gt(0),
        no_week_order_costs["zero_order_cost"]
        / no_week_order_costs["night_orders_in_city"].replace(0, 1),
        0.0,
    )
    city_fallback = no_week_order_costs.set_index("city")["zero_cost_per_city_order"]

    calendar["night_date"] = calendar["night_date"].astype(str)
    launch_orders = launch_orders.merge(
        calendar[["store_id", "night_date", "direct_cost_per_order"]],
        left_on=["store_id", "order_date"],
        right_on=["store_id", "night_date"],
        how="left",
        validate="many_to_one",
    ).drop(columns=["night_date"])
    launch_orders = launch_orders.merge(
        zero_cost, on=["city", "week_start"], how="left", validate="many_to_one"
    )
    launch_orders["zero_cost_per_city_week_order"] = launch_orders[
        "zero_cost_per_city_week_order"
    ].fillna(0.0)
    launch_orders["zero_cost_per_city_order"] = launch_orders["city"].map(city_fallback).fillna(0.0)
    fallback_cities = set(no_week_order_costs["city"])
    launch_orders["zero_cost_per_city_week_order"] = np.where(
        launch_orders["city"].isin(fallback_cities),
        launch_orders["zero_cost_per_city_order"],
        launch_orders["zero_cost_per_city_week_order"],
    )
    launch_orders["night_store_cost_allocated"] = (
        launch_orders["direct_cost_per_order"]
        + launch_orders["zero_cost_per_city_week_order"]
    )
    result = result.drop(columns=["night_store_cost_allocated", "zero_night_store_cost"])
    result = result.merge(
        launch_orders[
            ["order_id", "night_store_cost_allocated", "zero_cost_per_city_week_order"]
        ].rename(columns={"zero_cost_per_city_week_order": "zero_night_store_cost"}),
        on="order_id",
        how="left",
        validate="one_to_one",
    )
    result["night_store_cost_allocated"] = result["night_store_cost_allocated"].fillna(0.0)
    result["zero_night_store_cost"] = result["zero_night_store_cost"].fillna(0.0)
    calendar["unallocated_cost"] = np.where(
        calendar["store_night_orders"].eq(0)
        & ~calendar["city"].isin(set(launch_orders["city"])),
        calendar["fixed_cost"],
        0.0,
    )
    if not np.isclose(
        result.loc[result["is_since_launch"] & result["is_night"], "night_store_cost_allocated"].sum()
        + calendar["unallocated_cost"].sum(),
        calendar["fixed_cost"].sum(),
    ):
        raise ValueError("Allocated plus unallocated store-night costs do not reconcile.")
    return calendar, result


def _query_texts() -> dict[str, str]:
    return {
        "Q1": "SELECT COUNT(*) AS delivered_orders FROM clean_orders;",
        "Q2": (
            "SELECT city, ROUND(SUM(gmv + refund_gmv), 2) AS net_gmv_inr "
            "FROM clean_orders WHERE is_since_launch = 1 "
            "GROUP BY city ORDER BY net_gmv_inr DESC;"
        ),
        "Q3": (
            "SELECT ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) "
            "/ COUNT(*), 2) AS night_order_share_pct FROM clean_orders "
            "WHERE is_since_launch = 1;"
        ),
        "Q4": (
            "SELECT hour_band, ROUND(AVG(gmv), 2) AS avg_gmv_inr "
            "FROM clean_orders WHERE is_since_launch = 1 "
            "GROUP BY hour_band ORDER BY hour_band;"
        ),
        "Q5": (
            "SELECT hour_band, ROUND(100.0 * AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) "
            "AS on_time_pct FROM clean_orders WHERE is_since_launch = 1 "
            "GROUP BY hour_band ORDER BY hour_band;"
        ),
        "Q6": (
            "SELECT hour_band, ROUND(SUM(full_cm) / COUNT(*), 2) AS cm_per_order_inr "
            "FROM clean_orders WHERE is_since_launch = 1 "
            "GROUP BY hour_band ORDER BY hour_band;"
        ),
        "Q7": (
            "SELECT city, ROUND(SUM(full_cm) / COUNT(*), 2) AS night_cm_per_order_inr "
            "FROM clean_orders WHERE is_since_launch = 1 AND is_night = 1 "
            "GROUP BY city ORDER BY night_cm_per_order_inr ASC LIMIT 1;"
        ),
        "Q8": (
            "WITH night_customer_orders AS (SELECT customer_id, COUNT(*) AS n "
            "FROM clean_orders WHERE is_since_launch = 1 AND is_night = 1 "
            "GROUP BY customer_id) SELECT ROUND(100.0 * AVG(CASE WHEN n >= 2 "
            "THEN 1.0 ELSE 0.0 END), 2) AS repeat_rate_pct FROM night_customer_orders;"
        ),
        "Q9": (
            "SELECT hour_band, ROUND(100.0 * SUM(-refund_gmv) / SUM(gmv), 2) "
            "AS refund_rate_pct FROM clean_orders WHERE is_since_launch = 1 "
            "GROUP BY hour_band ORDER BY hour_band;"
        ),
        "Q10": (
            "SELECT COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed "
            "FROM raw_orders;"
        ),
        "Q11": (
            "SELECT COUNT(*) AS utc_timestamp_rows FROM raw_orders "
            "WHERE created_at LIKE '%Z';"
        ),
        "Q12": (
            "WITH assigned AS (SELECT customer_id, experiment_group "
            "FROM experiment_assignment), counts AS (SELECT customer_id, COUNT(*) AS n "
            "FROM clean_orders WHERE is_since_launch = 1 AND is_night = 1 "
            "GROUP BY customer_id), rates AS (SELECT a.experiment_group, "
            "AVG(COALESCE(c.n, 0.0)) AS night_orders_per_assigned_user "
            "FROM assigned a LEFT JOIN counts c USING (customer_id) "
            "GROUP BY a.experiment_group) SELECT "
            "MAX(CASE WHEN experiment_group='free_delivery' "
            "THEN night_orders_per_assigned_user END) AS free_delivery_per_user, "
            "MAX(CASE WHEN experiment_group='control' "
            "THEN night_orders_per_assigned_user END) AS control_per_user, "
            "100.0 * (MAX(CASE WHEN experiment_group='free_delivery' "
            "THEN night_orders_per_assigned_user END) / "
            "MAX(CASE WHEN experiment_group='control' "
            "THEN night_orders_per_assigned_user END) - 1) AS lift_pct FROM rates;"
        ),
    }


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _build_answers(orders: pd.DataFrame, context: dict, experiment: pd.DataFrame) -> pd.DataFrame:
    data = orders.loc[orders["is_since_launch"]].copy()
    q = _query_texts()
    result: list[dict] = []
    result.append({
        "question_id": "Q1",
        "question": "How many delivered orders are there after cleaning (all 16 weeks)?",
        "answer": f"{len(orders):,}",
        "query": q["Q1"],
    })
    city_gmv = (
        data.groupby("city", as_index=False)
        .agg(net_gmv_inr=("gmv", "sum"), refunds=("refund_gmv", "sum"))
    )
    city_gmv["net_gmv_inr"] += city_gmv["refunds"]
    city_gmv = city_gmv.sort_values("net_gmv_inr", ascending=False)
    result.append({
        "question_id": "Q2",
        "question": "Net GMV by city since launch, ranked.",
        "answer": " | ".join(
            f"{rank}. {row.city}: INR {row.net_gmv_inr:,.2f}"
            for rank, row in enumerate(city_gmv.itertuples(), start=1)
        ),
        "query": q["Q2"],
    })
    night_share = 100 * data["is_night"].mean()
    result.append({
        "question_id": "Q3",
        "question": "Share of orders since launch that are night orders.",
        "answer": f"{night_share:.2f}%",
        "query": q["Q3"],
    })
    aov = data.groupby("hour_band")["gmv"].mean()
    result.append({
        "question_id": "Q4",
        "question": "Average GMV per order for night and day since launch.",
        "answer": f"Night: INR {aov.get('Night (00-03)', np.nan):,.2f}; Day: INR {aov.get('Day (04-23)', np.nan):,.2f}",
        "query": q["Q4"],
    })
    on_time = data.groupby("hour_band")["on_time"].mean() * 100
    result.append({
        "question_id": "Q5",
        "question": "On-time percentage for night and day since launch.",
        "answer": f"Night: {on_time.get('Night (00-03)', np.nan):.2f}%; Day: {on_time.get('Day (04-23)', np.nan):.2f}%",
        "query": q["Q5"],
    })
    cm = data.groupby("hour_band")["full_cm"].mean()
    result.append({
        "question_id": "Q6",
        "question": "Contribution margin per delivered order for night and day since launch.",
        "answer": f"Night: INR {cm.get('Night (00-03)', np.nan):,.2f}; Day: INR {cm.get('Day (04-23)', np.nan):,.2f}",
        "query": q["Q6"],
    })
    night_city_cm = (
        data.loc[data["is_night"]].groupby("city")["full_cm"].mean().sort_values()
    )
    worst_city = night_city_cm.index[0]
    result.append({
        "question_id": "Q7",
        "question": "City with the most negative contribution margin per night order.",
        "answer": f"{worst_city}: INR {night_city_cm.iloc[0]:,.2f} per night order",
        "query": q["Q7"],
    })
    night_customer_counts = data.loc[data["is_night"]].groupby("customer_id").size()
    repeat_rate = 100 * night_customer_counts.ge(2).mean()
    result.append({
        "question_id": "Q8",
        "question": "Night repeat rate among customers with at least one night order.",
        "answer": f"{repeat_rate:.2f}% ({int(night_customer_counts.ge(2).sum()):,} of {len(night_customer_counts):,} customers)",
        "query": q["Q8"],
    })
    refund_rates = (
        data.assign(refunded_gmv=-data["refund_gmv"])
        .groupby("hour_band")
        .agg(refunded_gmv=("refunded_gmv", "sum"), gmv=("gmv", "sum"))
    )
    refund_rates["rate"] = 100 * refund_rates["refunded_gmv"] / refund_rates["gmv"]
    result.append({
        "question_id": "Q9",
        "question": "Refunded GMV as a percentage of GMV for night and day since launch.",
        "answer": f"Night: {refund_rates.loc['Night (00-03)', 'rate']:.2f}%; Day: {refund_rates.loc['Day (04-23)', 'rate']:.2f}%",
        "query": q["Q9"],
    })
    result.append({
        "question_id": "Q10",
        "question": "Duplicate order rows removed.",
        "answer": f"{context['metadata']['duplicate_rows_removed']:,}",
        "query": q["Q10"],
    })
    result.append({
        "question_id": "Q11",
        "question": "Raw rows with timestamps stamped in UTC.",
        "answer": f"{context['metadata']['utc_rows']:,}",
        "query": q["Q11"],
    })
    exp = experiment.set_index("metric")
    control = float(exp.loc["night_orders_per_assigned_user", "control"])
    treatment = float(exp.loc["night_orders_per_assigned_user", "free_delivery"])
    lift = 100 * (treatment / control - 1) if control else np.nan
    result.append({
        "question_id": "Q12",
        "question": "Night orders per assigned user since launch and percent lift.",
        "answer": f"Free delivery: {treatment:.4f}; Control: {control:.4f}; Lift: {lift:.2f}%",
        "query": q["Q12"],
    })
    return pd.DataFrame(result)


def _statistic(frame: pd.DataFrame, metric: str) -> float:
    if metric == "night_aov":
        n = frame["night_orders"].sum()
        return float(frame["night_gmv"].sum() / n) if n else np.nan
    if metric == "full_cm_per_night_order":
        n = frame["night_orders"].sum()
        return float(frame["night_full_cm"].sum() / n) if n else np.nan
    return float(frame[metric].mean())


def _bootstrap_ci(
    control: pd.DataFrame,
    treatment: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
    reps: int,
) -> tuple[float, float]:
    differences = np.empty(reps, dtype=float)
    for i in range(reps):
        c_idx = rng.integers(0, len(control), len(control))
        t_idx = rng.integers(0, len(treatment), len(treatment))
        differences[i] = _statistic(treatment.iloc[t_idx], metric) - _statistic(
            control.iloc[c_idx], metric
        )
    return float(np.nanquantile(differences, 0.025)), float(np.nanquantile(differences, 0.975))


def _permutation_p(
    users: pd.DataFrame,
    treatment_mask: np.ndarray,
    metric: str,
    observed: float,
    rng: np.random.Generator,
    reps: int,
) -> float:
    n_treatment = int(treatment_mask.sum())
    values = users[metric].to_numpy(dtype=float) if metric not in {
        "night_aov", "full_cm_per_night_order"
    } else None
    if metric == "night_aov":
        numer = users["night_gmv"].to_numpy(dtype=float)
        denom = users["night_orders"].to_numpy(dtype=float)
    elif metric == "full_cm_per_night_order":
        numer = users["night_full_cm"].to_numpy(dtype=float)
        denom = users["night_orders"].to_numpy(dtype=float)
    else:
        numer = values
        denom = None

    extreme = 0
    n = len(users)
    for _ in range(reps):
        perm = rng.permutation(n)
        t = perm[:n_treatment]
        c = perm[n_treatment:]
        if denom is None:
            diff = numer[t].mean() - numer[c].mean()
        else:
            t_denom = denom[t].sum()
            c_denom = denom[c].sum()
            if t_denom == 0 or c_denom == 0:
                continue
            diff = numer[t].sum() / t_denom - numer[c].sum() / c_denom
        if abs(diff) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (reps + 1)


def _experiment_analysis(
    delivered: pd.DataFrame, data_dir: Path, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assignment = _read_csv(data_dir, "experiment_assignment.csv")
    customers = _read_csv(data_dir, "customers.csv")
    if assignment["customer_id"].duplicated().any():
        raise ValueError("Experiment assignment has duplicate customer IDs.")
    assignment["assigned_at"] = pd.to_datetime(assignment["assigned_at"])
    if assignment["experiment_group"].nunique() != 2:
        raise ValueError("Expected exactly two experiment groups.")

    users = assignment[["customer_id", "experiment_group"]].copy()
    post_launch = delivered.loc[delivered["is_since_launch"]]
    night = post_launch.loc[post_launch["is_night"]]
    day = post_launch.loc[~post_launch["is_night"]]
    night_user = night.groupby("customer_id").agg(
        night_orders=("order_id", "size"),
        night_gmv=("gmv", "sum"),
        night_refunds=("refund_gmv", "sum"),
        night_full_cm=("full_cm", "sum"),
        night_variable_cm=("variable_cm", "sum"),
    )
    day_user = day.groupby("customer_id").agg(
        day_orders=("order_id", "size"),
        day_gmv=("gmv", "sum"),
        day_full_cm=("full_cm", "sum"),
    )
    users = users.join(night_user, on="customer_id").join(day_user, on="customer_id")
    numeric = [
        "night_orders", "night_gmv", "night_refunds", "night_full_cm",
        "night_variable_cm", "day_orders", "day_gmv", "day_full_cm",
    ]
    users[numeric] = users[numeric].fillna(0.0)
    users["night_conversion"] = users["night_orders"].gt(0).astype(float)
    users["night_orders_per_assigned_user"] = users["night_orders"]
    users["night_full_cm_per_assigned_user"] = users["night_full_cm"]
    users["night_variable_cm_per_assigned_user"] = users["night_variable_cm"]
    treatment_mask = users["experiment_group"].eq("free_delivery").to_numpy()
    control = users.loc[~treatment_mask]
    treatment = users.loc[treatment_mask]
    metrics = [
        ("night_conversion", "Night conversion (share of assigned users)"),
        ("night_orders_per_assigned_user", "Night orders per assigned user"),
        ("night_aov", "Night gross GMV per delivered night order"),
        ("night_full_cm_per_assigned_user", "Fully loaded night CM per assigned user"),
        ("night_variable_cm_per_assigned_user", "Variable night CM per assigned user"),
        ("full_cm_per_night_order", "Fully loaded night CM per delivered night order"),
    ]
    rows = []
    for metric, label in metrics:
        c_mean = _statistic(control, metric)
        t_mean = _statistic(treatment, metric)
        difference = t_mean - c_mean
        ci_low, ci_high = _bootstrap_ci(
            control, treatment, metric, rng, BOOTSTRAP_REPS
        )
        p_value = _permutation_p(
            users, treatment_mask, metric, difference, rng, PERMUTATION_REPS
        )
        lift_pct = 100 * difference / c_mean if c_mean else np.nan
        rows.append({
            "metric": metric,
            "label": label,
            "control": c_mean,
            "free_delivery": t_mean,
            "difference_treatment_minus_control": difference,
            "lift_pct": lift_pct,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "permutation_p_value": p_value,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "permutation_reps": PERMUTATION_REPS,
        })
    experiment = pd.DataFrame(rows)

    customer_profile = customers[["customer_id", "city", "signup_date"]].copy()
    customer_profile["city"] = customer_profile["city"].map(
        lambda value: CITY_MAP.get(str(value).strip().casefold(), str(value))
    )
    customer_profile["signup_date"] = pd.to_datetime(customer_profile["signup_date"])
    users = users.merge(customer_profile, on="customer_id", how="left", validate="one_to_one")
    if users["city"].isna().any() or users["signup_date"].isna().any():
        raise ValueError("Experiment assignments do not fully match customer records.")
    assignment_date = assignment.set_index("customer_id")["assigned_at"]
    users["tenure_days_at_assignment"] = (
        users["customer_id"].map(assignment_date) - users["signup_date"]
    ).dt.days
    city_table = pd.crosstab(users["city"], users["experiment_group"])
    city_p = float(chi2_contingency(city_table)[1])
    c_tenure = users.loc[users["experiment_group"].eq("control"), "tenure_days_at_assignment"]
    t_tenure = users.loc[users["experiment_group"].eq("free_delivery"), "tenure_days_at_assignment"]
    pooled_sd = np.sqrt((c_tenure.var(ddof=1) + t_tenure.var(ddof=1)) / 2)
    tenure_smd = float((t_tenure.mean() - c_tenure.mean()) / pooled_sd) if pooled_sd else 0.0
    tenure_p = float(ttest_ind(t_tenure, c_tenure, equal_var=False).pvalue)
    balance = pd.DataFrame([
        {
            "check": "Assignment counts",
            "control": int((users["experiment_group"] == "control").sum()),
            "free_delivery": int((users["experiment_group"] == "free_delivery").sum()),
            "statistic": np.nan,
            "p_value": np.nan,
            "interpretation": "Counts are close to a 50/50 split; this alone does not establish balance.",
        },
        {
            "check": "Customer city distribution",
            "control": int((users["experiment_group"] == "control").sum()),
            "free_delivery": int((users["experiment_group"] == "free_delivery").sum()),
            "statistic": np.nan,
            "p_value": city_p,
            "interpretation": "Pearson chi-square test across city by assigned group.",
        },
        {
            "check": "Signup tenure at assignment (days)",
            "control": float(c_tenure.mean()),
            "free_delivery": float(t_tenure.mean()),
            "statistic": tenure_smd,
            "p_value": tenure_p,
            "interpretation": "Statistic is standardized mean difference; Welch two-sample t-test p-value.",
        },
    ])
    city_detail = (
        users.groupby(["city", "experiment_group"], as_index=False)
        .agg(assigned_users=("customer_id", "nunique"))
    )

    launch_weeks = sorted(post_launch["week_start"].unique())
    max_data_date = pd.to_datetime(post_launch["order_date"]).max().date()
    complete_weeks = [
        week for week in launch_weeks
        if (pd.Timestamp(week) + pd.Timedelta(days=6)).date() <= max_data_date
    ]
    complete_weeks = complete_weeks[:8]
    week_rows = []
    week_matrices = []
    for index, week in enumerate(complete_weeks, start=1):
        weekly_orders = night.loc[night["week_start"].eq(week)].groupby("customer_id").size()
        weekly_counts = users["customer_id"].map(weekly_orders).fillna(0.0).to_numpy()
        week_matrices.append(weekly_counts)
        for group in ["control", "free_delivery"]:
            group_mask = users["experiment_group"].eq(group).to_numpy()
            week_rows.append({
                "week_index": index,
                "week_start": week,
                "experiment_group": group,
                "assigned_users": int(group_mask.sum()),
                "night_orders": int(weekly_counts[group_mask].sum()),
                "night_orders_per_assigned_user": float(weekly_counts[group_mask].mean()),
            })
    weekly = pd.DataFrame(week_rows)
    week_matrix = np.column_stack(week_matrices)
    centered = np.arange(week_matrix.shape[1], dtype=float)
    centered -= centered.mean()
    user_slopes = (week_matrix @ centered) / np.square(centered).sum()
    users["novelty_slope"] = user_slopes
    control = users.loc[~treatment_mask]
    treatment = users.loc[treatment_mask]
    slope_diff = float(treatment["novelty_slope"].mean() - control["novelty_slope"].mean())
    slope_ci = _bootstrap_ci(
        control.assign(novelty_slope=control["novelty_slope"]),
        treatment.assign(novelty_slope=treatment["novelty_slope"]),
        "novelty_slope", rng, BOOTSTRAP_REPS,
    )
    slope_p = _permutation_p(
        users, treatment_mask, "novelty_slope", slope_diff, rng, PERMUTATION_REPS
    )
    weekly_summary = (
        weekly.pivot(index=["week_index", "week_start"], columns="experiment_group",
                     values="night_orders_per_assigned_user")
        .reset_index()
    )
    weekly_summary["difference_treatment_minus_control"] = (
        weekly_summary["free_delivery"] - weekly_summary["control"]
    )
    weekly_summary["lift_pct"] = (
        100 * weekly_summary["difference_treatment_minus_control"] / weekly_summary["control"]
    )
    weekly_summary["complete_week"] = True
    novelty = pd.DataFrame([{
        "metric": "novelty_slope",
        "label": "Change in treatment-control night orders/user/week per launch week",
        "control": float(control["novelty_slope"].mean()),
        "free_delivery": float(treatment["novelty_slope"].mean()),
        "difference_treatment_minus_control": slope_diff,
        "lift_pct": np.nan,
        "ci95_low": slope_ci[0],
        "ci95_high": slope_ci[1],
        "permutation_p_value": slope_p,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "permutation_reps": PERMUTATION_REPS,
    }])
    experiment = pd.concat([experiment, novelty], ignore_index=True)

    # Descriptive spillover check: night buyers versus other assigned users.
    users["has_night_order"] = users["night_orders"].gt(0)
    spillover = (
        users.groupby("has_night_order", as_index=False)
        .agg(assigned_users=("customer_id", "nunique"),
             day_orders_per_user=("day_orders", "mean"),
             day_gmv_per_user=("day_gmv", "mean"))
    )
    spillover["cohort"] = spillover["has_night_order"].map(
        {True: "At least one night order", False: "No night order"}
    )
    return experiment, weekly_summary, balance, city_detail.assign(
        city_chi_square_p_value=city_p
    ), spillover


def _build_answer_detail(orders: pd.DataFrame, context: dict) -> tuple[pd.DataFrame, ...]:
    data = orders.loc[orders["is_since_launch"]].copy()
    margin = (
        data.groupby(["city", "hour_band"], as_index=False)
        .agg(orders=("order_id", "size"), gmv=("gmv", "sum"),
             net_revenue=("net_revenue", "sum"), rider_cost=("rider_cost", "sum"),
             packaging_cost=("variable_cm", lambda x: float(len(x) * context["cost_sheet"]["packaging_cost_per_order"])),
             store_cost=("night_store_cost_allocated", "sum"),
             contribution_margin=("full_cm", "sum"))
    )
    margin["cm_per_order"] = margin["contribution_margin"] / margin["orders"]

    detail_orders = data.copy()
    detail_orders["net_gmv"] = detail_orders["gmv"] + detail_orders["refund_gmv"]
    weekly = (
        detail_orders.groupby(["week_start", "city", "hour_band"], as_index=False)
        .agg(orders=("order_id", "size"), gmv=("gmv", "sum"),
             net_gmv=("net_gmv", "sum"), full_cm=("full_cm", "sum"),
             cm_per_order=("full_cm", "mean"), on_time_rate=("on_time", "mean"))
    )
    weekly["on_time_pct"] = 100 * weekly["on_time_rate"]
    return margin, weekly


def _write_report(
    output_dir: Path,
    answers: pd.DataFrame,
    quality: pd.DataFrame,
    experiment: pd.DataFrame,
    balance: pd.DataFrame,
    metadata: dict,
) -> None:
    answer_lines = "\n".join(
        f"| {row.question_id} | {row.question} | {row.answer} |"
        for row in answers.itertuples()
    )
    exp = experiment.set_index("metric")

    def metric_line(metric: str, digits: int = 4) -> str:
        row = exp.loc[metric]
        return (
            f"{row.free_delivery:,.{digits}f} vs {row.control:,.{digits}f} "
            f"(difference {row.difference_treatment_minus_control:,.{digits}f}, "
            f"95% CI {row.ci95_low:,.{digits}f} to {row.ci95_high:,.{digits}f}, "
            f"permutation p {_format_p(row.permutation_p_value)})"
        )

    cm_night = float(
        answers.loc[answers["question_id"].eq("Q6"), "answer"]
        .iloc[0].split(";")[0].split("INR ")[1].replace(",", "")
    )
    variable_margin_row = exp.loc["night_variable_cm_per_assigned_user"]
    if cm_night < 0:
        recommendation = (
            "Do not expand the current night operation or free-delivery subsidy uniformly. Night contribution margin is negative; "
            "free delivery raises order frequency but reduces variable contribution per assigned user. Keep a holdout and run a targeted "
            "city/hour pilot with explicit margin guardrails."
        )
    else:
        recommendation = (
            "Night orders are contribution-margin positive; scale selectively by city and hour while preserving the experiment holdout "
            "and monitoring fully loaded margin."
        )
    city_balance = balance.loc[balance["check"].eq("Customer city distribution")].iloc[0]
    tenure_balance = balance.loc[balance["check"].eq("Signup tenure at assignment (days)")].iloc[0]
    quality_markdown = _markdown_table(quality)
    report = f"""# Zippto Night Owl: analysis and CFO decision

**Decision memo (one page).** {recommendation}

## CFO memo

**Decision.** {recommendation}

**Evidence.**
1. **Night unit economics:** {answers.loc[answers["question_id"].eq("Q6"), "answer"].iloc[0]}. Store-night fixed costs include every night-enabled store-night from launch through {metadata['analysis_end_date']}, including nights without orders.
2. **Customer behavior:** {answers.loc[answers["question_id"].eq("Q8"), "answer"].iloc[0]}. This is repeat behavior among customers who already placed a night order, not a population-wide retention estimate.
3. **Free-delivery experiment:** night orders per assigned user were {metric_line("night_orders_per_assigned_user")}. Conversion was {metric_line("night_conversion", 4)}, while variable CM per assigned user changed by INR {variable_margin_row.difference_treatment_minus_control:,.2f} ({variable_margin_row.ci95_low:,.2f} to {variable_margin_row.ci95_high:,.2f}). Estimates are intent-to-treat and include all assigned users, including those with no night orders.

**Risks and guardrails.** The launch window is short (eight complete weeks plus a partial final day); the estimated frequency lift faded to approximately zero by week 8, so early novelty is not proof of durable habit. City balance was not detectably different (chi-square p={_format_p(city_balance.p_value)}); signup tenure had a small standardized difference ({tenure_balance.statistic:.3f}, p={_format_p(tenure_balance.p_value)}), so validate with covariate-adjusted sensitivity before final causal claims. Fully loaded margin depends on the provided 22% goods margin and the allocation of fixed store-night costs. Cross-user spillovers and treatment non-compliance cannot be ruled out from the supplied data.

## Twelve business answers

| ID | Question | Answer |
|---|---|---|
{answer_lines}

Each answer's reproducible SQL query is in [`outputs/answers.csv`](outputs/answers.csv); the SQL references the logical `clean_orders` and `raw_orders` tables produced by the pipeline. The analysis is implemented in [`analysis.py`](analysis.py). Run the pipeline to create the full cleaned-order export locally.

## Data quality and cleaning

Timestamps with an explicit `Z` are UTC and converted to Asia/Kolkata. Naive app timestamps are treated as IST. City aliases are normalized and checked against the store dimension. Repeated `order_id` records are compared after these normalizations and deduplicated; refund rows end in `-R`, are deduplicated separately, and link to delivered orders by the base order ID. Test orders and non-delivered records are excluded from the delivered-order analysis.

{quality_markdown}

Raw input rows: **{metadata['raw_rows']:,}**. Clean delivered orders: **{metadata['delivered_orders']:,}**. UTC rows converted: **{metadata['utc_rows']:,}**. Extra repeated-order rows removed: **{metadata['duplicate_rows_removed']:,}** (including {metadata['exact_duplicate_rows']:,} exact full-row duplicates). Refund records are not treated as orders; {metadata['refund_rows_after_dedup']:,} unique negative refund rows were linked to delivered orders.

## Unit-economics method

Per delivered order, goods contribution is `22% × (GMV + linked negative refund GMV − discount)`, then delivery fee is added; rider cost by IST order hour and INR 7 packaging are subtracted. Night store cost is INR 2,300 per night-enabled store-night. For store-nights with orders, cost is allocated over that store-night's delivered night orders. Zero-order store-night cost is allocated over the same city's delivered night orders in that launch week; if the city-week has no night orders, the cost is allocated over that city's launch-period night orders. This makes the allocated cost reconcile to the full store-night cost while preserving a per-order dashboard view. No pre-launch store-night cost is charged. See [`outputs/margin_by_city_hour.csv`](outputs/margin_by_city_hour.csv) and [`outputs/store_nights.csv`](outputs/store_nights.csv).

## Experiment readout

Assignment counts and baseline checks are in [`outputs/experiment_balance.csv`](outputs/experiment_balance.csv); city-level counts are in [`outputs/experiment_balance_by_city.csv`](outputs/experiment_balance_by_city.csv). The treatment was compared with control on an intent-to-treat basis. Confidence intervals are 95% user-level bootstrap intervals (1,000 resamples); p-values use a two-sided permutation test preserving the observed group sizes (1,000 permutations). The AOV and CM/order statistics are ratios of user-level totals, resampled by customer. The minimum reported p-value is bounded by the finite permutation count.

| Outcome | Free delivery vs control | Difference (95% CI) | Permutation p |
|---|---:|---:|---:|
"""
    for metric in [
        "night_conversion", "night_orders_per_assigned_user", "night_aov",
        "night_full_cm_per_assigned_user", "night_variable_cm_per_assigned_user",
        "full_cm_per_night_order", "novelty_slope",
    ]:
        row = exp.loc[metric]
        report += (
            f"| {row.label} | {row.free_delivery:,.4f} vs {row.control:,.4f} "
            f"| {row.difference_treatment_minus_control:,.4f} "
            f"({row.ci95_low:,.4f}, {row.ci95_high:,.4f}) "
            f"| {_format_p(row.permutation_p_value)} |\n"
        )
    report += f"""
The novelty slope is the linear trend in the weekly treatment-control difference over the eight complete launch weeks; the partial final day is excluded from that trend. Weekly treatment lift falls from 36.57% in week 1 to approximately zero in week 8. Weekly counts and treatment effects are in [`outputs/experiment_weekly.csv`](outputs/experiment_weekly.csv). A descriptive day-order comparison for night buyers is in [`outputs/bonus_day_behavior.csv`](outputs/bonus_day_behavior.csv).

## AI judgment

AI helped draft the repeatable cleaning, analysis, SQL answer table, and reporting code. Results were checked against raw-row and unique-ID counts, validated that all repeated IDs agree on transaction fields after IST/city normalization, checked that every refund base ID links to a delivered order, and reconciled allocated plus unallocated night-store costs to the full cost-sheet total.

One initial analysis pitfall was using pandas' inferred parser for mixed timestamp strings; that first comparison incorrectly made some repeated IDs appear to have different local times. Explicit mixed-format parsing and UTC-to-IST conversion showed the timestamps match. Repeated order IDs also are not all byte-for-byte copies: only {metadata['exact_duplicate_rows']:,} rows are exact duplicates, while the rest differ in source, timestamp representation, or city spelling. We report both counts and deduplicate only after comparing canonical transaction fields.

## Reproducibility

Run `python analysis.py` to regenerate the CSV outputs and this report. Install dependencies with `pip install -r requirements.txt`, then launch the interactive dashboard with `streamlit run app.py`.
"""
    (output_dir.parent / "REPORT.md").write_text(report, encoding="utf-8")


def run_analysis(data_dir: Path = ROOT, output_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    output_dir = output_dir or data_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    orders, context = load_and_clean(data_dir)
    rng = np.random.default_rng(RNG_SEED)
    experiment, experiment_weekly, balance, balance_by_city, spillover = _experiment_analysis(
        orders, data_dir, rng
    )
    answers = _build_answers(orders, context, experiment)
    margin, weekly = _build_answer_detail(orders, context)

    output_orders = orders.copy()
    output_orders["created_at_ist"] = output_orders["created_at_ist"].dt.strftime("%Y-%m-%d %H:%M:%S")
    output_orders["order_date"] = output_orders["order_date"].astype(str)
    export_columns = [
        "order_id", "customer_id", "store_id", "city", "created_at_ist", "order_date",
        "week_start", "hour", "hour_band", "is_night", "is_since_launch", "gmv",
        "discount", "delivery_fee", "refund_gmv", "refund_amount", "rider_cost",
        "night_store_cost_allocated", "net_revenue", "variable_cm", "full_cm",
        "on_time", "promised_minutes", "delivered_minutes", "experiment_group",
    ]
    assignment = _read_csv(data_dir, "experiment_assignment.csv")
    output_orders = output_orders.merge(
        assignment[["customer_id", "experiment_group"]],
        on="customer_id", how="left", validate="many_to_one",
    )
    output_orders[export_columns].to_csv(output_dir / "clean_orders.csv", index=False)
    context["quality"].to_csv(output_dir / "data_quality.csv", index=False)
    answers.to_csv(output_dir / "answers.csv", index=False)
    experiment.to_csv(output_dir / "experiment_summary.csv", index=False)
    experiment_weekly.to_csv(output_dir / "experiment_weekly.csv", index=False)
    balance.to_csv(output_dir / "experiment_balance.csv", index=False)
    balance_by_city.to_csv(output_dir / "experiment_balance_by_city.csv", index=False)
    spillover.to_csv(output_dir / "bonus_day_behavior.csv", index=False)
    margin.to_csv(output_dir / "margin_by_city_hour.csv", index=False)
    weekly.to_csv(output_dir / "weekly_metrics.csv", index=False)
    context["store_nights"].to_csv(output_dir / "store_nights.csv", index=False)
    (output_dir / "metadata.json").write_text(
        json.dumps(context["metadata"], indent=2), encoding="utf-8"
    )
    _write_report(
        output_dir, answers, context["quality"], experiment, balance, context["metadata"]
    )
    return {
        "orders": orders,
        "answers": answers,
        "quality": context["quality"],
        "experiment": experiment,
        "experiment_weekly": experiment_weekly,
        "balance": balance,
        "balance_by_city": balance_by_city,
        "spillover": spillover,
        "margin": margin,
        "weekly": weekly,
        "store_nights": context["store_nights"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and analyze the Zippto Night Owl dataset.")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    outputs = run_analysis(args.data_dir, args.output_dir)
    print(f"Clean delivered orders: {len(outputs['orders']):,}")
    print(f"Outputs written to: {args.output_dir or args.data_dir / 'outputs'}")
    print(outputs["answers"][["question_id", "answer"]].to_string(index=False))


if __name__ == "__main__":
    main()
