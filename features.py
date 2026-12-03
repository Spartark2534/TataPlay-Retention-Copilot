
"""Shared feature engineering for Tata Play churn prediction and retention copilot."""

import pandas as pd


NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_subscriber_features(
    subscribers: pd.DataFrame,
    recharges: pd.DataFrame,
    snapshot_date: str = "2026-03-31",
) -> pd.DataFrame:
    """
    Build one modelling row per subscriber using subscriber and recharge data.

    Recharge counts cover the six-month period ending on snapshot_date.
    Recency is calculated from the latest successful recharge on or before
    snapshot_date. Missing feature values are not imputed.

    Parameters:
        subscribers: Cleaned subscriber DataFrame.
        recharges: Cleaned recharge DataFrame.
        snapshot_date: Date at which subscriber features are calculated.

    Returns:
        DataFrame containing subscriber_id, 12 numeric features,
        4 categorical features, and churned.
    """
    snapshot = pd.Timestamp(snapshot_date)
    period_start = snapshot - pd.DateOffset(months=6)

    subscriber_ids = subscribers["subscriber_id"]

    # Work on a copy so the original recharge data is not modified.
    recharge_data = recharges[
        ["subscriber_id", "recharge_date", "status"]
    ].copy()

    recharge_data["recharge_date"] = pd.to_datetime(
        recharge_data["recharge_date"], errors="coerce"
    )

    # Count successful and failed recharges in the six-month window.
    window = recharge_data[
        recharge_data["recharge_date"].between(
            period_start, snapshot, inclusive="both"
        )
    ]

    counts = (
        window[window["status"].isin(["success", "failed"])]
        .groupby(["subscriber_id", "status"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["success", "failed"], fill_value=0)
    )

    # Calculate days since the latest successful recharge.
    successful = recharge_data[
        (recharge_data["status"] == "success")
        & (recharge_data["recharge_date"] <= snapshot)
    ]

    latest_success = successful.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    recency = (snapshot - latest_success).dt.days

    # Preserve subscriber ordering and original feature values.
    result = subscribers[
        ["subscriber_id"] + NUMERIC_FEATURES[:9] + CATEGORICAL_FEATURES + ["churned"]
    ].copy()

    # Subscribers without recharge records receive zero counts.
    result["n_success_6m"] = (
        result["subscriber_id"].map(counts["success"]).fillna(0).astype(int)
    )

    result["n_failed_6m"] = (
        result["subscriber_id"].map(counts["failed"]).fillna(0).astype(int)
    )

    # Missing recency remains NaN; no imputation is performed.
    result["recency_days"] = result["subscriber_id"].map(recency)

    # Arrange columns in the required order.
    return result[
        ["subscriber_id"] + FEATURE_COLUMNS + ["churned"]
    ]
