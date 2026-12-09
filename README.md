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
- fastapi: `0.115.6`
- uvicorn: `0.54.0`
- joblib: `1.6.0`
- nltk: `3.10.4`
