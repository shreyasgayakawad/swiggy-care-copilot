"""Part B: Customer segmentation using K-Means on customer-level RFM-like metrics."""
from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEG_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level table to one row per customer_id."""
    cust = (
        orders_df.groupby("customer_id", as_index=False)[SEG_FEATURES]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(cust_df: pd.DataFrame, k_min: int = 2, k_max: int = 6) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """Standardize customer features and compute K-Means inertia and silhouette for K in [k_min, k_max]."""
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(cust_df[SEG_FEATURES])
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette": float(silhouette_score(x_scaled, labels)),
        })
    return pd.DataFrame(rows), scaler, x_scaled


def _assign_business_names(cust_df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Map numeric cluster IDs to descriptive business names from cluster centroids."""
    tmp = cust_df.copy()
    tmp["cluster"] = labels
    means = tmp.groupby("cluster")[SEG_FEATURES].mean()
    names: dict[int, str] = {}
    used = set()
    # Highest avg_order_value_inr -> High-Value Regulars
    hv_id = int(means["avg_order_value_inr"].idxmax())
    names[hv_id] = "High-Value Regulars"
    used.add(hv_id)
    # Remaining with highest orders_last_90d -> Frequent Budget
    rem = means.drop(index=list(used))
    freq_id = int(rem["orders_last_90d"].idxmax())
    names[freq_id] = "Frequent Budget"
    used.add(freq_id)
    # Any remaining -> New Low-Frequency
    for cid in means.index:
        if cid not in used:
            names[int(cid)] = "New Low-Frequency"
    return names


def run_segmentation(
    features_path: str = os.path.join("data", "processed", "orders_features.csv"),
    chosen_k: int = 3,
) -> dict:
    """Fit K-Means (chosen_k), attach segment to orders_features, and save artifacts."""
    orders_df = pd.read_csv(features_path)
    cust_df = build_customer_table(orders_df)
    k_table, scaler, x_scaled = evaluate_k_range(cust_df, 2, 6)

    kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(x_scaled)
    seg_map = _assign_business_names(cust_df, labels)

    cust_df["segment"] = [seg_map[int(c)] for c in labels]
    cust_map = cust_df[["customer_id", "segment"]].copy()

    orders_model = orders_df.merge(cust_map, on="customer_id", how="left")
    assert int(orders_model["segment"].isna().sum()) == 0, "Missing segment after join"

    cust_counts = cust_df.groupby("segment", as_index=False).agg(
        customers=("customer_id", "count"),
        mean_orders_90d=("orders_last_90d", "mean"),
        mean_aov_inr=("avg_order_value_inr", "mean"),
        mean_tenure_days=("customer_tenure_days", "mean"),
    )
    order_refunds = orders_model.groupby("segment", as_index=False).agg(
        orders=("order_id", "count"),
        refund_rate_pct=("refund_requested", lambda s: float(s.mean() * 100)),
    )
    profile = cust_counts.merge(order_refunds, on="segment")

    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    orders_model.to_csv(os.path.join("data", "processed", "orders_model.csv"), index=False)
    cust_map.to_csv(os.path.join("data", "processed", "customer_segments.csv"), index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "segment_names": seg_map,
            "features": SEG_FEATURES,
        },
        os.path.join("models", "segmenter.pkl"),
    )
    return {"k_table": k_table, "profile": profile, "n_customers": len(cust_df)}


if __name__ == "__main__":
    res = run_segmentation(chosen_k=3)
    print("Customers:", res["n_customers"])
    print("\nK evaluation:\n", res["k_table"].to_string(index=False))
    print("\nSegment profile:\n", res["profile"].to_string(index=False))
