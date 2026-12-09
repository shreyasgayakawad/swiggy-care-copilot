"""End-to-end verification tests for Swiggy Care Copilot (Parts A-F)."""
from __future__ import annotations

import os
import re
import unittest
import numpy as np
import pandas as pd

from src.data import audit_orders, clean_orders, read_orders, read_tickets
from src.features import build_features
from src.llm import MIN_SCORE, answer, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.rag import chunk_by_section, chunk_fixed_size, cosine_sim, retrieve
from src.text import clean_text, classify_ticket, preprocess, tfidf_manual
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy
from src.agent import run_agent


class TestSwiggyCareCopilot(unittest.TestCase):
    def test_required_paths_exist(self) -> None:
        required = [
            "README.md",
            "requirements.txt",
            "app.py",
            "data/raw/orders.csv",
            "data/raw/tickets.csv",
            "data/raw/policies.md",
            "data/processed/orders_clean.csv",
            "data/processed/orders_features.csv",
            "data/processed/orders_model.csv",
            "data/processed/customer_segments.csv",
            "data/processed/policy_store.json",
            "src/generate_data.py",
            "src/data.py",
            "src/features.py",
            "src/segments.py",
            "src/train.py",
            "src/predict.py",
            "src/text.py",
            "src/rag.py",
            "src/llm.py",
            "src/tools.py",
            "src/memory.py",
            "src/agent.py",
            "models/segmenter.pkl",
            "models/model_v1.pkl",
            "models/model_v2.pkl",
            "models/ticket_tfidf_v1.pkl",
            "models/ticket_mlp_v1.pt",
            "models/model_registry.md",
            "prompts/system_prompt.md",
            "docs/data_audit.md",
            "docs/eda_findings.md",
            "docs/modelling_report.md",
            "docs/text_report.md",
            "docs/rag_report.md",
            "docs/agent_report.md",
            "docs/api_log.md",
        ]
        for p in required:
            self.assertTrue(os.path.exists(p), f"Missing required path: {p}")

    def test_part_a_cleaning_and_features(self) -> None:
        raw = read_orders()
        audit = audit_orders(raw)
        self.assertEqual(audit["shape"], (4080, 21))
        self.assertEqual(audit["duplicates"], 80)
        clean = clean_orders(raw)
        self.assertEqual(len(clean), 4000)
        self.assertEqual(int(clean.isna().sum().sum()), 0)
        self.assertTrue(clean["order_id"].is_unique)
        feat = build_features(clean)
        self.assertEqual(int(feat["distance_band"].isna().sum()), 0)
        self.assertEqual(set(feat["membership_level_code"].unique()), {0, 1, 2})

    def test_part_b_and_f_predict_parity(self) -> None:
        self.assertIsNotNone(load_model("v1"))
        self.assertIsNotNone(load_model("v2"))
        self.assertEqual(RISK_THRESHOLD, 0.2)
        df = pd.read_csv("data/processed/orders_clean.csv")
        batch_probs = predict_batch("data/processed/orders_clean.csv", "data/processed/orders_predictions.csv")
        sub = df.head(20).drop(columns=["refund_requested"])
        one_probs = np.array([predict_one(r.to_dict()) for _, r in sub.iterrows()])
        self.assertLess(float(np.max(np.abs(batch_probs[:20] - one_probs))), 1e-9)

    def test_part_c_text_and_classifier(self) -> None:
        tk = read_tickets()
        for t in tk["ticket_text"]:
            c = clean_text(t)
            self.assertIsNone(re.search(r"http|www|@|#|\d|[^\w\s]", c))
        cat, conf = classify_ticket("my order has not arrived and it is late")
        self.assertEqual(cat, "late_delivery")
        self.assertGreater(conf, 0.5)

    def test_part_d_rag_and_mock_llm(self) -> None:
        self.assertEqual(len(chunk_by_section()), 12)
        self.assertGreater(len(chunk_fixed_size()), 12)
        res = retrieve("How long does a card refund take?", k=3)
        self.assertEqual(res[0]["id"], "P02")
        self.assertEqual(answer("What is the capital of Australia?"), "No policy found for this question.")

    def test_part_e_agent_boundaries(self) -> None:
        r_empty = run_agent("   ", Memory())
        self.assertEqual(r_empty["tools_called"], [])
        r_mal = run_agent("Where is ORD00026?", Memory())
        self.assertEqual(r_mal["tools_called"], [])
        r_unk = run_agent("ORD999999 never reached me", Memory())
        self.assertEqual(r_unk["tools_called"], ["get_order_details"])
        r_ok = run_agent("ORD000266 was delivered so late, what do I get?", Memory())
        self.assertIn("100", r_ok["answer"])
        self.assertIn("[P01]", r_ok["answer"])


if __name__ == "__main__":
    unittest.main()
