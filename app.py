"""Part F: FastAPI application serving refund-risk prediction, ticket triage, and care agent."""
from __future__ import annotations

from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")
SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    order_id: str = "ORD000000"
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str = Field(..., min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def non_blank_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty or whitespace")
        return v


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be empty or whitespace")
        return v


@app.get("/health")
def health() -> dict:
    art = load_model("v2")
    return {
        "status": "ok",
        "model_version": art.get("version", "v2"),
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(req: OrderRiskRequest) -> dict:
    prob = predict_one(req.model_dump(), version="v2")
    return {
        "risk_probability": prob,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
        "model_version": "v2",
    }


@app.post("/triage")
def triage(req: TriageRequest) -> dict:
    category, confidence = classify_ticket(req.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if req.session_id not in SESSIONS:
        SESSIONS[req.session_id] = Memory()
    res = run_agent(req.message, SESSIONS[req.session_id])
    return {
        "session_id": req.session_id,
        "answer": res["answer"],
        "category": res["category"],
        "tools_called": res["tools_called"],
        "trace": res["trace"],
    }


def generate_api_log() -> None:
    """Start uvicorn on localhost, exercise all endpoints, benchmark batch vs real-time, and write docs/api_log.md."""
    import json
    import os
    import subprocess
    import sys
    import time
    import httpx
    import pandas as pd
    from src.predict import predict_batch

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = "http://127.0.0.1:8000"
        client = httpx.Client(trust_env=False, timeout=30.0)
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if proc.poll() is not None:
                err_out = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                raise RuntimeError(f"uvicorn exited early ({proc.returncode}): {err_out}")
            try:
                r = client.get(f"{base}/health", timeout=2.0)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            err_out = proc.stderr.read(2000).decode(errors="replace") if proc.stderr else ""
            raise RuntimeError(f"FastAPI server failed to start within 45s: {err_out}")

        df = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
        o1 = df.iloc[0].drop(labels=["refund_requested"]).to_dict()
        o2 = df.iloc[5].drop(labels=["refund_requested"]).to_dict()
        o_bad = dict(o1)
        o_bad["items_count"] = 0

        calls = {
            "POST /predict-risk": [
                ("Valid order (ORD000001)", o1),
                ("Valid order #2", o2),
                ("Invalid payload (items_count=0)", o_bad),
            ],
            "POST /triage": [
                ("Valid late delivery ticket", {"text": "My order is delayed by 45 minutes and still not here"}),
                ("Valid payment failure ticket", {"text": "Money debited via UPI but order not confirmed"}),
                ("Invalid empty text", {"text": "   "}),
            ],
            "POST /ask": [
                ("Valid order compensation query", {"message": "ORD000266 was very late, what do I get?", "session_id": "s1"}),
                ("Valid policy query", {"message": "How long does a card refund take?", "session_id": "s1"}),
                ("Invalid blank message", {"message": "   ", "session_id": "s1"}),
            ],
        }

        fence = "```"
        lines = [
            "# API Request Log & Batch vs. Real-Time Benchmark",
            "",
            "## 1. Server Start-Up Command",
            f"{fence}bash",
            "uvicorn app:app --host 127.0.0.1 --port 8000",
            fence,
            "",
        ]

        t_h0 = time.perf_counter()
        h_resp = client.get(f"{base}/health", timeout=10.0)
        h_ms = (time.perf_counter() - t_h0) * 1000
        lines += [
            f"## 2. Health Check (`GET /health` -> HTTP {h_resp.status_code}, {h_ms:.2f} ms)",
            f"{fence}json",
            json.dumps(h_resp.json(), indent=2),
            fence,
            "",
        ]

        for ep, items in calls.items():
            path = ep.split()[1]
            lines.append(f"## {ep}")
            for label, payload in items:
                t0 = time.perf_counter()
                resp = client.post(f"{base}{path}", json=payload, timeout=30.0)
                ms = (time.perf_counter() - t0) * 1000
                lines += [
                    f"### {label} (HTTP {resp.status_code}, {ms:.2f} ms)",
                    "**Request:**",
                    f"{fence}json",
                    json.dumps(payload, indent=2),
                    fence,
                    "**Response:**",
                    f"{fence}json",
                    json.dumps(resp.json(), indent=2),
                    fence,
                    "",
                ]

        rows = df.head(100).drop(columns=["refund_requested"]).to_dict(orient="records")
        _ = predict_one(rows[0])
        t0 = time.perf_counter()
        for r in rows:
            _ = predict_one(r)
        one_total_ms = (time.perf_counter() - t0) * 1000
        one_avg_ms = one_total_ms / 100

        t2 = time.perf_counter()
        _ = predict_batch(
            os.path.join("data", "processed", "orders_clean.csv"),
            os.path.join("data", "processed", "orders_predictions.csv"),
        )
        batch_total_ms = (time.perf_counter() - t2) * 1000
        batch_per_order_ms = batch_total_ms / len(df)

        lines += [
            "## Batch vs. Real-Time Prediction Timing",
            "| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |",
            "|---|---|---|---|",
            f"| Real-time (`predict_one`) | 100 sequential orders | {one_total_ms:.2f} | {one_avg_ms:.3f} |",
            f"| Batch (`predict_batch`) | 4,000 orders (CSV to CSV) | {batch_total_ms:.2f} | {batch_per_order_ms:.4f} |",
            "",
            (
                "Use **`predict_one`** for live care-agent chats (`/ask`) and real-time order-risk checks (`/predict-risk`), "
                "where a single order arrives at a time and needs an immediate response in ~20 ms. Use **`predict_batch`** for "
                "scheduled nightly or hourly sweeps across thousands of active orders to flag high-risk deliveries for proactive "
                "care outreach, where vectorized feature building and inference cut per-order cost dramatically."
            ),
        ]
        os.makedirs("docs", exist_ok=True)
        with open(os.path.join("docs", "api_log.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("Wrote docs/api_log.md successfully")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    generate_api_log()
