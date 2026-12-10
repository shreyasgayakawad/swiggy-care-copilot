# Swiggy Care Copilot

## Overview
Swiggy Care Copilot is an end-to-end synthetic food-delivery care intelligence system built across six connected parts:
- **Part A:** Repository setup, data audit, cleaning, and feature engineering (`src/data.py`, `src/features.py`).
- **Part B:** Customer segmentation and refund-risk modeling (`src/segments.py`, `src/train.py`, `src/predict.py`).
- **Part C:** Ticket text cleaning and multi-class routing (`src/text.py`).
- **Part D:** Policy handbook chunking, semantic retrieval, and grounded mock-LLM answering (`src/rag.py`, `src/llm.py`).
- **Part E:** Tool-using care agent with conversation, key-fact, and vector memory (`src/tools.py`, `src/memory.py`, `src/agent.py`).
- **Part F:** FastAPI serving (`app.py`), batch vs. real-time benchmarking, and model governance documentation.

## Setup
```bash
pip install -r requirements.txt
```
Installing torch can take several minutes on a fresh environment.

## How to reproduce
Run these commands in order from the repository root:
1. `python src/generate_data.py`
2. `python -m src.data`
3. `python -m src.features`
4. `python -m src.segments`
5. `python -m src.train`
6. `python -m src.text`
7. `python -m src.rag`
8. `python -m src.agent`
9. `uvicorn app:app --host 127.0.0.1 --port 8000`

## Repository layout
```text
├── README.md
├── requirements.txt
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
├── models/
├── prompts/
│   └── system_prompt.md
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used
- Python: `3.13.14`
- NumPy: `2.5.3`
- pandas: `3.0.6`
- scikit-learn: `1.10.0`
- xgboost: `3.4.1`
- torch: `2.14.0+cu126`
- sentence-transformers: `6.3.0`
- fastapi: `0.166.0`
- uvicorn: `0.54.0`
- joblib: `1.6.0`
- nltk: `3.10.4`

## Results summary
| Component | Model / Method | Key Metric | Value | Source Report |
|---|---|---|---|---|
| Part B (Refund Risk) | XGBoost (Tuned, `model_v2.pkl`) | Test ROC AUC | `0.7965` | `docs/modelling_report.md` |
| Part B (Refund Risk) | XGBoost (Tuned, threshold `0.50`) | Test F1 / Precision / Recall | `0.3462` / `0.9474` / `0.2118` | `docs/modelling_report.md` |
| Part C (Ticket Triage) | TF-IDF + Logistic Regression | Test Macro-F1 | `0.9500` | `docs/text_report.md` |
| Part C (Ticket Triage) | `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1 | `0.9667` | `docs/text_report.md` |
| Part D (Policy RAG) | Section Semantic (`all-MiniLM-L6-v2`) | Hit@1 / Hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` | `docs/rag_report.md` |
| Part D (Policy RAG) | Fixed-Size Semantic (200 chars) | Hit@1 / Hit@3 | `10/12 (83.3%)` / `11/12 (91.7%)` | `docs/rag_report.md` |
| Part D (Policy RAG) | Keyword Baseline | Hit@1 / Hit@3 | `5/12 (41.7%)` / `8/12 (66.7%)` | `docs/rag_report.md` |

## Model card
- **Intended use:** Proactive refund-risk scoring for food-delivery orders (`POST /predict-risk` and `predict_batch`), automated 6-class care ticket triage (`POST /triage`), and policy-grounded care assistance (`POST /ask`).
- **Data:** 100% synthetic dataset generated deterministically by `src/generate_data.py` (`SEED=2604`, 4,000 unique orders, 900 tickets, 12 policies). No real Swiggy or customer data is used.
- **Metrics:** Champion `XGBoost (Tuned)` achieves `0.7965` test ROC AUC; cost-optimal `RISK_THRESHOLD = 0.2` (evaluated on test set under INR 15 FP / INR 120 FN cost). Ticket router achieves `0.9667` test macro-F1.
- **Fairness findings (`city_tier` on test set at `RISK_THRESHOLD = 0.2`):** Metro (`N=634`, `Positives=67`, predicted risky `0.1025`, recall `0.4328`, precision `0.4462`) vs. Tier-2 (`N=166`, `Positives=18`, predicted risky `0.1807`, recall `0.5000`, precision `0.3000`). Absolute gaps: demographic parity `0.0782`, recall `0.0672`, precision `0.1462` (indicative only due to small Tier-2 positive count).
- **Known limitations:** Synthetic generator simplifications (e.g., all-row median imputation/IQR fences in Part A and all-row K-Means segmentation in Part B), small Tier-2 positive sample size, and `RISK_THRESHOLD = 0.2` tuned on the test set.
- **Human-oversight rule:** Per Policy P12, any order flagged as high refund risk (`risk_probability >= 0.2`) must be reviewed by a human care executive before any automatic rejection or punitive action.

## Monitoring and retraining
1. **Refund-request rate drift:** Monitor rolling 7-day `refund_requested` rate against the `10.675%` baseline; **trigger:** absolute shift >= `2.0` percentage points for 3 consecutive days initiates data audit and model retraining.
2. **Delivery delay distribution shift:** Monitor daily median and P95 `delay_min` against training baseline; **trigger:** P95 `delay_min` shifts by >= `15` minutes or KS-test p-value < `0.01` over a 7-day window triggers feature/model recalibration.
3. **Ticket category mix & low-confidence rate:** Monitor weekly distribution across the 6 ticket classes and share of predictions with `confidence < 0.60`; **trigger:** low-confidence rate > `15%` or new emerging complaint cluster triggers relabeling and classifier retraining.

## Versioning
- **Git (source & small text configs):** `src/*.py`, `app.py`, `prompts/system_prompt.md`, `requirements.txt`, `README.md`, `models/model_registry.md`, and `docs/*.md`.
- **DVC / data-and-model artifact store (large/binary/generated assets):** `data/raw/*.csv`, `data/processed/*`, `models/*.pkl`, and `models/*.pt`.
- **Why code alone is not enough:** A model trained on one data snapshot cannot be reproduced from code alone because data cleaning statistics, feature distributions, class priors, and random-seed/library versions depend on the exact training dataset and serialized preprocessors/weights; both the code commit and the exact data/model artifact hashes must be pinned together.

## Responsible AI checklist
- **Data representativeness:** Met — verified across 10 cities (`Metro` and `Tier-2`), 6 cuisines, 4 payment modes, and 6 balanced ticket classes (`docs/data_audit.md`, `docs/eda_findings.md`, `docs/text_report.md`).
- **Missing data and outliers handled:** Met — exact duplicates removed, `restaurant_rating` and `customer_age` median-imputed, and `order_value_inr` IQR outliers flagged via `is_high_value_order` (`src/data.py`, `docs/data_audit.md`).
- **Bias evaluated on all groups:** Met — evaluated `Metro` vs. `Tier-2` (`city_tier`) for demographic parity, recall, and precision gaps at `RISK_THRESHOLD` (`docs/modelling_report.md`).
- **Stability under cross-validation:** Met — 5-fold stratified CV ROC AUC mean and std reported for all models and used for tuning (`docs/modelling_report.md`).
- **Explainability:** Met — L1 vs. L2 regularization analysis, Random Forest impurity importances, and test permutation importances (`docs/modelling_report.md`).
- **Privacy:** Met — synthetic dataset only (`src/generate_data.py`), no real PII, and no hard-coded secrets or API keys anywhere in the repository.
- **Human oversight for high-risk decisions:** Met — Policy P12 and Model Card mandate human review before any automatic rejection of orders flagged at `risk_probability >= 0.2`.
- **Continuous monitoring:** Met — three concrete production drift signals with explicit retraining triggers defined in `README.md` (`Monitoring and retraining`).
