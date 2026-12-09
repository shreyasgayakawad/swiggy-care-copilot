"""Parts B & F: Model loading, single-order inference, and batch prediction."""
from __future__ import annotations

import os
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.features import build_features

RISK_THRESHOLD = 0.2

_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_SEGMENTS_CACHE: pd.DataFrame | None = None
_SEGMENTER_CACHE: dict[str, Any] | None = None


def load_model(version: str = "v2") -> dict[str, Any]:
    """Load serialized model artifact ('v1' or 'v2') from models/."""
    ver = version.lower().replace(".pkl", "").replace("model_", "")
    if ver not in {"v1", "v2"}:
        raise ValueError(f"Unsupported model version: {version!r}. Expected 'v1' or 'v2'.")
    if ver not in _MODEL_CACHE:
        path = os.path.join("models", f"model_{ver}.pkl")
        _MODEL_CACHE[ver] = joblib.load(path)
    return _MODEL_CACHE[ver]


def _get_customer_segments() -> pd.DataFrame:
    global _SEGMENTS_CACHE
    if _SEGMENTS_CACHE is None:
        seg_path = os.path.join("data", "processed", "customer_segments.csv")
        _SEGMENTS_CACHE = pd.read_csv(seg_path)
    return _SEGMENTS_CACHE


def _get_segmenter() -> dict[str, Any]:
    global _SEGMENTER_CACHE
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(os.path.join("models", "segmenter.pkl"))
    return _SEGMENTER_CACHE


def prepare_model_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Build Part A features, attach customer segment, encode dummies, and align columns."""
    feat = build_features(df)
    seg_df = _get_customer_segments()
    merged = feat.merge(seg_df, on="customer_id", how="left")

    missing_mask = merged["segment"].isna()
    if missing_mask.any():
        seg_art = _get_segmenter()
        cols = seg_art["features"]
        x_seg = seg_art["scaler"].transform(merged.loc[missing_mask, cols])
        clusters = seg_art["kmeans"].predict(x_seg)
        merged.loc[missing_mask, "segment"] = [seg_art["segment_names"][int(c)] for c in clusters]

    merged["is_high_value_order"] = merged["is_high_value_order"].astype(int)
    merged = pd.get_dummies(merged, columns=["distance_band", "segment"], dtype=int)
    return merged.reindex(columns=feature_cols, fill_value=0).astype(float)


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund-request probability for a single cleaned order dictionary."""
    artifact = load_model(version)
    df = pd.DataFrame([order_dict])
    x = prepare_model_matrix(df, artifact["feature_cols"])
    prob = float(artifact["model"].predict_proba(x)[:, 1][0])
    return prob


def predict_batch(
    input_csv: str,
    output_csv: str,
    version: str = "v2",
) -> np.ndarray:
    """Predict refund-request probabilities and flags for a CSV of cleaned orders."""
    artifact = load_model(version)
    df = pd.read_csv(input_csv)
    x = prepare_model_matrix(df, artifact["feature_cols"])
    probs = artifact["model"].predict_proba(x)[:, 1].astype(float)

    out_df = df.copy()
    out_df["risk_probability"] = probs
    out_df["risk_flag"] = (probs >= RISK_THRESHOLD).astype(int)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    return probs
