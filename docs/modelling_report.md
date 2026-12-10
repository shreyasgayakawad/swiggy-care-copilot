# Refund-Risk Modelling & Segmentation Report

## 1. Customer Segmentation (K-Means, K = 2 to 6)
| k | inertia | silhouette |
| --- | --- | --- |
| 2.0000 | 1473.6338 | 0.5337 |
| 3.0000 | 465.9061 | 0.7000 |
| 4.0000 | 362.4480 | 0.5825 |
| 5.0000 | 305.2331 | 0.5777 |
| 6.0000 | 260.3505 | 0.4919 |

**Choice of K = 3:** Inertia drops sharply from 1,473.63 (K=2) to 465.91 (K=3) before flattening out at K=4 (362.45), forming a clear elbow at K=3. Simultaneously, the silhouette score peaks at K=3 (0.7000 vs 0.5337 at K=2 and 0.5825 at K=4), confirming three well-separated customer personas.

### Segment Profile Table (1,048 Customers / 4,000 Orders)
| segment | customers | mean_orders_90d | mean_aov_inr | mean_tenure_days | orders | refund_rate_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Frequent Budget | 412 | 14.0049 | 278.5850 | 704.5728 | 2605 | 9.9040 |
| High-Value Regulars | 270 | 5.1222 | 740.0037 | 510.9926 | 720 | 12.7778 |
| New Low-Frequency | 366 | 2.2213 | 325.9481 | 60.9863 | 675 | 11.4074 |

## 2. Stratified Train / Test Split (`random_state=42`)
- **Train:** 3200 orders | Positives (`refund_requested=1`): 342 (10.688%) | Negatives: 2858
- **Test:** 800 orders | Positives (`refund_requested=1`): 85 (10.625%) | Negatives: 715

## 3. Baseline & Logistic Regression
- **Always-'no refund' dummy accuracy on test set:** 0.8938 (89.38%)
Accuracy is a poor metric here because only 10.68% of orders request a refund, so predicting 'no refund' for every order achieves nearly 90% accuracy while catching zero actual refund risks. We instead need ranking and threshold-aware metrics such as ROC AUC, precision, recall, and F1.

### Logistic Regression Test Confusion Matrix (threshold = 0.50)
| Actual \ Predicted | Pred 0 (No Refund) | Pred 1 (Refund) |
|---|---|---|
| Actual 0 | 713 | 2 |
| Actual 1 | 67 | 18 |

## 4. Untuned Model Comparison & 5-Fold Stratified CV
| Model | Train ROC AUC | CV ROC AUC Mean | CV ROC AUC Std | Overfit Gap (Train - CV) | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7907 | 0.7650 | 0.0314 | 0.0257 | 0.9000 | 0.2118 | 0.3429 | 0.7941 |
| Random Forest | 1.0000 | 0.7274 | 0.0171 | 0.2726 | 0.9375 | 0.1765 | 0.2970 | 0.7466 |
| XGBoost | 0.9909 | 0.7266 | 0.0121 | 0.2643 | 0.7500 | 0.2118 | 0.3303 | 0.7344 |

- **Logistic Regression:** Train-CV gap is minimal, indicating low variance / no overfitting.
- **Random Forest:** Train ROC AUC is near 1.0000 while CV ROC AUC is lower, indicating noticeable overfitting on the training folds.
- **XGBoost:** Shows a moderate positive Train-CV gap, indicating mild overfitting that hyperparameter tuning can control.

## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring='roc_auc'`)
We chose `roc_auc` as the tuning metric because `refund_requested` is imbalanced (~10.7% positive) and the operational threshold is set afterward using asymmetric business costs.

| Model | Combinations | Best CV ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest (GridSearchCV) | 27 | 0.7629 | 1.0000 | 0.1765 | 0.3000 | 0.7786 |
| XGBoost (RandomizedSearchCV) | 18 | 0.7743 | 0.9474 | 0.2118 | 0.3462 | 0.7965 |

- **Random Forest `best_params_`:** `{'max_depth': 6, 'min_samples_leaf': 5, 'n_estimators': 350}`
- **XGBoost `best_params_`:** `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`
- **Champion chosen by CV ROC AUC:** **XGBoost (Tuned)**

## 6. Cost-Based Decision Threshold (Test Set)
Cost model: INR 15 per False Positive, INR 120 per False Negative. *(Limitation: this threshold table is evaluated and selected on the test set.)*

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | Total Cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 38.0000 | 57.0000 | 47.0000 | 658.0000 | 0.4000 | 0.4471 | 0.4222 | 6495.0000 |
| 0.3000 | 26.0000 | 18.0000 | 59.0000 | 697.0000 | 0.5909 | 0.3059 | 0.4031 | 7350.0000 |
| 0.4000 | 20.0000 | 1.0000 | 65.0000 | 714.0000 | 0.9524 | 0.2353 | 0.3774 | 7815.0000 |
| 0.5000 | 18.0000 | 1.0000 | 67.0000 | 714.0000 | 0.9474 | 0.2118 | 0.3462 | 8055.0000 |

- **Cheapest threshold (`RISK_THRESHOLD`):** `0.2` (Total cost = INR 6495)
RISK_THRESHOLD=0.2 is the lowest value in the required grid (0.2, 0.3, 0.4, 0.5), so the true cost minimum may lie below 0.2; the brief restricts the grid, so lower values were not evaluated.

## 7. Regularization & Feature Interpretation
- **L2 Logistic Regression (`C=0.1, solver='liblinear'`):** 0 exact zero coefficients.
- **L1 Logistic Regression (`C=0.1, solver='liblinear'`):** 25 exact zero coefficients.
- **Features removed by L1 (25):** `['order_value_inr', 'delivery_distance_km', 'promised_eta_min', 'customer_age', 'customer_tenure_days', 'is_high_value_order', 'order_month', 'order_dayofweek', 'is_weekend', 'delay_ratio', 'value_per_item', 'membership_level_code', 'city_tier_Metro', 'city_tier_Tier-2', 'cuisine_category_North Indian', 'cuisine_category_South Indian', 'payment_mode_Card', 'payment_mode_Cash on Delivery', 'payment_mode_Wallet', 'weather_Clear', 'weather_Rain', 'distance_band_medium', 'segment_Frequent Budget', 'segment_High-Value Regulars', 'segment_New Low-Frequency']`
- **Untuned Random Forest OOB Score:** `0.9028`

### Top 10 Impurity Importances vs. Test Permutation Importance (`scoring='roc_auc'`)
| Feature | Impurity Importance | Test Perm AUC Mean | Test Perm AUC Std |
| --- | --- | --- | --- |
| delay_ratio | 0.1083 | 0.0353 | 0.0170 |
| delay_min | 0.0991 | 0.0309 | 0.0164 |
| actual_delivery_min | 0.0910 | 0.0143 | 0.0102 |
| value_per_item | 0.0568 | 0.0018 | 0.0099 |
| order_value_inr | 0.0542 | -0.0026 | 0.0081 |
| avg_order_value_inr | 0.0531 | 0.0043 | 0.0071 |
| customer_tenure_days | 0.0527 | 0.0041 | 0.0024 |
| restaurant_rating | 0.0511 | 0.0246 | 0.0088 |
| delivery_distance_km | 0.0493 | -0.0063 | 0.0072 |
| promised_eta_min | 0.0451 | -0.0098 | 0.0060 |

The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make strong business sense because late deliveries and lower-rated restaurants directly drive customer dissatisfaction and refund requests. Features with near-zero or negative test permutation AUC (such as noisy calendar or weakly correlated attributes) carry little real predictive signal beyond training-set splits.

## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD`)
| city_tier | Test N | Positives | Predicted Risky Rate | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.1025 | 0.4328 | 0.4462 |
| Tier-2 | 166 | 18 | 0.1807 | 0.5000 | 0.3000 |

- **Demographic parity gap (|Predicted Risky Rate gap|):** `0.0782`
- **Equalized odds — Recall gap:** `0.0672`
- **Equalized odds — Precision gap:** `0.1462`
Note: Tier-2 has only ~18 positive test orders, so these gaps are indicative only. While Tier-2 orders experience higher raw delays and a higher predicted-risky rate, a large recall or precision disparity would be unacceptable for automated actions; a concrete mitigation would be group-specific threshold calibration or adding explicit city-tier fairness constraints during post-processing.
