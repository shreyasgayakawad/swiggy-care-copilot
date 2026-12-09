# Model Registry

| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (at 0.5) | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression | Default baseline (`random_state=42`) | 0.7941 | 0.3429 | 2026-12-10 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost (Tuned) | `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}` | 0.7965 | 0.3462 | 2026-12-10 |
