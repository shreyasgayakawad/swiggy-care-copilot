"""Part A: Feature engineering for Swiggy Care Copilot."""
from __future__ import annotations

import os
import pandas as pd


MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 2.0, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["short", "medium", "long", "very_long"]
NOMINAL_COLS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build modelling features from cleaned orders without scaling."""
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        out["order_date"] = pd.to_datetime(out["order_date"])

    out["order_month"] = out["order_date"].dt.month
    out["order_dayofweek"] = out["order_date"].dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(
        out["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )
    assert int(out["distance_band"].isna().sum()) == 0, "distance_band has missing values"

    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_MAP)
    assert int(out["membership_level_code"].isna().sum()) == 0, "Unmapped membership_level"

    out = pd.get_dummies(out, columns=NOMINAL_COLS, dtype=int)
    return out


if __name__ == "__main__":
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    clean_df = pd.read_csv(clean_path)
    feat_df = build_features(clean_df)
    out_path = os.path.join("data", "processed", "orders_features.csv")
    feat_df.to_csv(out_path, index=False)
    print("Saved features:", feat_df.shape, "to", out_path)
