"""Part E: Plain Python tools for order lookup, delay compensation, risk prediction, and policy search."""
from __future__ import annotations

import os
import re
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
_ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
_ORDERS_DF: pd.DataFrame | None = None


def _get_orders_df() -> pd.DataFrame:
    global _ORDERS_DF
    if _ORDERS_DF is None:
        _ORDERS_DF = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_DF


def _validate_order_id(order_id: str) -> str | None:
    oid = str(order_id).strip().upper()
    if not _ORDER_ID_RE.fullmatch(oid):
        return None
    return oid


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return key delivery and billing fields."""
    oid = _validate_order_id(order_id)
    if oid is None:
        return {"error": f"Malformed order ID '{order_id}'. Expected ORD followed by exactly 6 digits."}
    df = _get_orders_df()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found."}
    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to compute late-delivery wallet credit (INR 50 >= 30m, INR 100 >= 60m)."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = int(details["delay_min"])
    if delay >= 60:
        comp = 100
    elif delay >= 30:
        comp = 50
    else:
        comp = 0
    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": comp,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Predict refund-request probability for an order using Part A features and model_v2.pkl."""
    oid = _validate_order_id(order_id)
    if oid is None:
        return {"error": f"Malformed order ID '{order_id}'. Expected ORD followed by exactly 6 digits."}
    df = _get_orders_df()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order '{oid}' was not found."}
    row_dict = match.iloc[0].drop(labels=["refund_requested"]).to_dict()
    prob = predict_one(row_dict, version="v2")
    return {
        "order_id": oid,
        "risk_probability": prob,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict:
    """Retrieve the top-3 relevant policy sections from Part D."""
    results = retrieve(query, k=3)
    return {"query": query, "results": results}
