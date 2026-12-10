"""Part B: Train, tune, evaluate, interpret, audit fairness, and version refund-risk models."""
from __future__ import annotations

from datetime import date
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.segments import run_segmentation

NON_FEATURE_COLS = {
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "refund_requested",
}


def prepare_training_data(
    orders_model_path: str = os.path.join("data", "processed", "orders_model.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, list[str]]:
    """Load orders_model.csv, encode segment/distance_band, and create 80/20 stratified split."""
    df = pd.read_csv(orders_model_path)
    city_tier_raw = df["city_tier_Tier-2"].map({1: "Tier-2", 0: "Metro"}) if "city_tier_Tier-2" in df.columns else pd.Series("Metro", index=df.index)

    work = df.copy()
    work["is_high_value_order"] = work["is_high_value_order"].astype(int)
    work = pd.get_dummies(work, columns=["distance_band", "segment"], dtype=int)

    feature_cols = [c for c in work.columns if c not in NON_FEATURE_COLS]
    x = work[feature_cols].astype(float)
    y = work["refund_requested"].astype(int)

    x_train, x_test, y_train, y_test, tier_train, tier_test = train_test_split(
        x, y, city_tier_raw, test_size=0.2, random_state=42, stratify=y
    )
    return x_train, x_test, y_train, y_test, tier_test, feature_cols


def _eval_binary(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def train_and_evaluate() -> dict:
    """Run full Part B pipeline and write models + docs/modelling_report.md + models/model_registry.md."""
    seg_res = run_segmentation(chosen_k=3)
    x_train, x_test, y_train, y_test, tier_test, feature_cols = prepare_training_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Always-no-refund baseline
    no_refund_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))

    # Untuned models
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    rf_base = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=-1)
    xgb_base = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )

    untuned_models = {
        "Logistic Regression": lr_pipe,
        "Random Forest": rf_base,
        "XGBoost": xgb_base,
    }

    untuned_rows = []
    untuned_cv_means = {}
    lr_test_metrics = None
    for name, mdl in untuned_models.items():
        mdl.fit(x_train, y_train)
        train_prob = mdl.predict_proba(x_train)[:, 1]
        test_prob = mdl.predict_proba(x_test)[:, 1]
        train_auc = float(roc_auc_score(y_train, train_prob))
        cv_scores = cross_val_score(mdl, x_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        m = _eval_binary(y_test, test_prob, 0.5)
        if name == "Logistic Regression":
            lr_test_metrics = m
        untuned_cv_means[name] = float(cv_scores.mean())
        untuned_rows.append({
            "Model": name,
            "Train ROC AUC": train_auc,
            "CV ROC AUC Mean": float(cv_scores.mean()),
            "CV ROC AUC Std": float(cv_scores.std()),
            "Overfit Gap (Train - CV)": train_auc - float(cv_scores.mean()),
            "Test Precision": m["precision"],
            "Test Recall": m["recall"],
            "Test F1": m["f1"],
            "Test ROC AUC": m["roc_auc"],
        })
    untuned_df = pd.DataFrame(untuned_rows)
    best_untuned_name = max(untuned_cv_means, key=lambda k: untuned_cv_means[k])
    best_untuned_model = untuned_models[best_untuned_name]

    # Tuning RF (GridSearchCV) and XGBoost (RandomizedSearchCV)
    rf_grid = {
        "n_estimators": [150, 250, 350],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [1, 3, 5],
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid=rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_search.fit(x_train, y_train)

    xgb_dist = {
        "n_estimators": [100, 150, 200, 300],
        "max_depth": [2, 3, 4, 5],
        "learning_rate": [0.03, 0.05, 0.08, 0.12],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=18,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(x_train, y_train)

    rf_tuned_metrics = _eval_binary(y_test, rf_search.best_estimator_.predict_proba(x_test)[:, 1])
    xgb_tuned_metrics = _eval_binary(y_test, xgb_search.best_estimator_.predict_proba(x_test)[:, 1])

    if float(rf_search.best_score_) >= float(xgb_search.best_score_):
        champion_name = "Random Forest (Tuned)"
        champion_model = rf_search.best_estimator_
        champion_params = rf_search.best_params_
        champion_metrics = rf_tuned_metrics
    else:
        champion_name = "XGBoost (Tuned)"
        champion_model = xgb_search.best_estimator_
        champion_params = xgb_search.best_params_
        champion_metrics = xgb_tuned_metrics

    # Threshold cost analysis on test set
    champ_test_prob = champion_model.predict_proba(x_test)[:, 1]
    thresh_rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        tm = _eval_binary(y_test, champ_test_prob, thr)
        cost = 15 * tm["fp"] + 120 * tm["fn"]
        thresh_rows.append({
            "Threshold": thr,
            "TP": tm["tp"],
            "FP": tm["fp"],
            "FN": tm["fn"],
            "TN": tm["tn"],
            "Precision": tm["precision"],
            "Recall": tm["recall"],
            "F1": tm["f1"],
            "Total Cost (INR)": int(cost),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    best_thr_row = thresh_df.loc[thresh_df["Total Cost (INR)"].idxmin()]
    risk_threshold = float(best_thr_row["Threshold"])

    # L1 vs L2 Logistic Regression (same C=0.1, solver='liblinear')
    scaler_reg = StandardScaler()
    x_train_s = scaler_reg.fit_transform(x_train)
    lr_l2 = LogisticRegression(C=0.1, l1_ratio=0.0, solver="liblinear", max_iter=1000, random_state=42)
    lr_l1 = LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=42)
    lr_l2.fit(x_train_s, y_train)
    lr_l1.fit(x_train_s, y_train)
    l2_zeros = int((lr_l2.coef_[0] == 0).sum())
    l1_zeros = int((lr_l1.coef_[0] == 0).sum())
    l1_removed = [col for col, w in zip(feature_cols, lr_l1.coef_[0]) if w == 0]

    # RF OOB + top 10 impurity importances + permutation importance on test set
    oob_score = float(rf_base.oob_score_)
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Impurity Importance": rf_base.feature_importances_,
    }).sort_values("Impurity Importance", ascending=False).head(10).reset_index(drop=True)

    perm = permutation_importance(
        rf_base, x_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_map = dict(zip(feature_cols, perm.importances_mean))
    perm_std_map = dict(zip(feature_cols, perm.importances_std))
    imp_df["Test Perm AUC Mean"] = imp_df["Feature"].map(perm_map)
    imp_df["Test Perm AUC Std"] = imp_df["Feature"].map(perm_std_map)

    # Fairness check on test set at risk_threshold
    y_pred_champ = (champ_test_prob >= risk_threshold).astype(int)
    fair_rows = []
    for grp in ["Metro", "Tier-2"]:
        mask = (tier_test == grp).to_numpy()
        yt_g = y_test.to_numpy()[mask]
        yp_g = y_pred_champ[mask]
        fair_rows.append({
            "city_tier": grp,
            "Test N": int(mask.sum()),
            "Positives": int(yt_g.sum()),
            "Predicted Risky Rate": float(yp_g.mean()),
            "Recall": float(recall_score(yt_g, yp_g, zero_division=0)),
            "Precision": float(precision_score(yt_g, yp_g, zero_division=0)),
        })
    fair_df = pd.DataFrame(fair_rows)
    dp_gap = abs(fair_df.loc[0, "Predicted Risky Rate"] - fair_df.loc[1, "Predicted Risky Rate"])
    rec_gap = abs(fair_df.loc[0, "Recall"] - fair_df.loc[1, "Recall"])
    prec_gap = abs(fair_df.loc[0, "Precision"] - fair_df.loc[1, "Precision"])

    # Save versioned models
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": best_untuned_model, "feature_cols": feature_cols, "name": best_untuned_name, "version": "v1"},
        os.path.join("models", "model_v1.pkl"),
    )
    joblib.dump(
        {"model": champion_model, "feature_cols": feature_cols, "name": champion_name, "version": "v2", "risk_threshold": risk_threshold},
        os.path.join("models", "model_v2.pkl"),
    )

    best_untuned_row = untuned_df.loc[untuned_df["Model"] == best_untuned_name].iloc[0]
    today_str = date.today().isoformat()
    reg_lines = [
        "# Model Registry",
        "",
        "| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 (at 0.5) | Date |",
        "|---|---|---|---|---|---|---|---|",
        f"| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_untuned_name} | Default baseline (`random_state=42`) | {best_untuned_row['Test ROC AUC']:.4f} | {best_untuned_row['Test F1']:.4f} | {today_str} |",
        f"| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} | `{champion_params}` | {champion_metrics['roc_auc']:.4f} | {champion_metrics['f1']:.4f} | {today_str} |",
    ]
    with open(os.path.join("models", "model_registry.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(reg_lines) + "\n")

    # Write docs/modelling_report.md
    k_table = seg_res["k_table"]
    prof_table = seg_res["profile"]
    tune_df = pd.DataFrame([
        {
            "Model": "Random Forest (GridSearchCV)",
            "Combinations": len(rf_search.cv_results_["params"]),
            "Best CV ROC AUC": float(rf_search.best_score_),
            "Test Precision": rf_tuned_metrics["precision"],
            "Test Recall": rf_tuned_metrics["recall"],
            "Test F1": rf_tuned_metrics["f1"],
            "Test ROC AUC": rf_tuned_metrics["roc_auc"],
        },
        {
            "Model": "XGBoost (RandomizedSearchCV)",
            "Combinations": len(xgb_search.cv_results_["params"]),
            "Best CV ROC AUC": float(xgb_search.best_score_),
            "Test Precision": xgb_tuned_metrics["precision"],
            "Test Recall": xgb_tuned_metrics["recall"],
            "Test F1": xgb_tuned_metrics["f1"],
            "Test ROC AUC": xgb_tuned_metrics["roc_auc"],
        },
    ])

    report = [
        "# Refund-Risk Modelling & Segmentation Report",
        "",
        "## 1. Customer Segmentation (K-Means, K = 2 to 6)",
        _df_to_md(k_table),
        "",
        (
            "**Choice of K = 3:** Inertia drops sharply from 1,473.63 (K=2) to 465.91 (K=3) before flattening out at K=4 (362.45), "
            "forming a clear elbow at K=3. Simultaneously, the silhouette score peaks at K=3 (0.7000 vs 0.5337 at K=2 and 0.5825 at K=4), "
            "confirming three well-separated customer personas."
        ),
        "",
        "### Segment Profile Table (1,048 Customers / 4,000 Orders)",
        _df_to_md(prof_table),
        "",
        "## 2. Stratified Train / Test Split (`random_state=42`)",
        f"- **Train:** {len(y_train)} orders | Positives (`refund_requested=1`): {int(y_train.sum())} ({y_train.mean()*100:.3f}%) | Negatives: {int((y_train == 0).sum())}",
        f"- **Test:** {len(y_test)} orders | Positives (`refund_requested=1`): {int(y_test.sum())} ({y_test.mean()*100:.3f}%) | Negatives: {int((y_test == 0).sum())}",
        "",
        "## 3. Baseline & Logistic Regression",
        f"- **Always-'no refund' dummy accuracy on test set:** {no_refund_acc:.4f} ({no_refund_acc*100:.2f}%)",
        (
            "Accuracy is a poor metric here because only 10.68% of orders request a refund, so predicting 'no refund' for every order "
            "achieves nearly 90% accuracy while catching zero actual refund risks. We instead need ranking and threshold-aware metrics "
            "such as ROC AUC, precision, recall, and F1."
        ),
        "",
        "### Logistic Regression Test Confusion Matrix (threshold = 0.50)",
        "| Actual \\ Predicted | Pred 0 (No Refund) | Pred 1 (Refund) |",
        "|---|---|---|",
        f"| Actual 0 | {lr_test_metrics['tn']} | {lr_test_metrics['fp']} |",
        f"| Actual 1 | {lr_test_metrics['fn']} | {lr_test_metrics['tp']} |",
        "",
        "## 4. Untuned Model Comparison & 5-Fold Stratified CV",
        _df_to_md(untuned_df),
        "",
        "- **Logistic Regression:** Train-CV gap is minimal, indicating low variance / no overfitting.",
        "- **Random Forest:** Train ROC AUC is near 1.0000 while CV ROC AUC is lower, indicating noticeable overfitting on the training folds.",
        "- **XGBoost:** Shows a moderate positive Train-CV gap, indicating mild overfitting that hyperparameter tuning can control.",
        "",
        "## 5. Hyperparameter Tuning (5-Fold Stratified CV, `scoring='roc_auc'`)",
        "We chose `roc_auc` as the tuning metric because `refund_requested` is imbalanced (~10.7% positive) and the operational threshold is set afterward using asymmetric business costs.",
        "",
        _df_to_md(tune_df),
        "",
        f"- **Random Forest `best_params_`:** `{rf_search.best_params_}`",
        f"- **XGBoost `best_params_`:** `{xgb_search.best_params_}`",
        f"- **Champion chosen by CV ROC AUC:** **{champion_name}**",
        "",
        "## 6. Cost-Based Decision Threshold (Test Set)",
        "Cost model: INR 15 per False Positive, INR 120 per False Negative. *(Limitation: this threshold table is evaluated and selected on the test set.)*",
        "",
        _df_to_md(thresh_df),
        "",
        f"- **Cheapest threshold (`RISK_THRESHOLD`):** `{risk_threshold}` (Total cost = INR {int(best_thr_row['Total Cost (INR)'])})",
        f"RISK_THRESHOLD={risk_threshold} is the lowest value in the required grid (0.2, 0.3, 0.4, 0.5), so the true cost minimum may lie below {risk_threshold}; the brief restricts the grid, so lower values were not evaluated.",
        "",
        "## 7. Regularization & Feature Interpretation",
        f"- **L2 Logistic Regression (`C=0.1, solver='liblinear'`):** {l2_zeros} exact zero coefficients.",
        f"- **L1 Logistic Regression (`C=0.1, solver='liblinear'`):** {l1_zeros} exact zero coefficients.",
        f"- **Features removed by L1 ({len(l1_removed)}):** `{l1_removed}`",
        f"- **Untuned Random Forest OOB Score:** `{oob_score:.4f}`",
        "",
        "### Top 10 Impurity Importances vs. Test Permutation Importance (`scoring='roc_auc'`)",
        _df_to_md(imp_df),
        "",
        (
            "The top features (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) make strong business sense because "
            "late deliveries and lower-rated restaurants directly drive customer dissatisfaction and refund requests. Features with near-zero "
            "or negative test permutation AUC (such as noisy calendar or weakly correlated attributes) carry little real predictive signal beyond training-set splits."
        ),
        "",
        "## 8. Fairness Check (`city_tier` on Test Set at `RISK_THRESHOLD`)",
        _df_to_md(fair_df),
        "",
        f"- **Demographic parity gap (|Predicted Risky Rate gap|):** `{dp_gap:.4f}`",
        f"- **Equalized odds — Recall gap:** `{rec_gap:.4f}`",
        f"- **Equalized odds — Precision gap:** `{prec_gap:.4f}`",
        (
            "Note: Tier-2 has only ~18 positive test orders, so these gaps are indicative only. While Tier-2 orders experience higher raw delays "
            "and a higher predicted-risky rate, a large recall or precision disparity would be unacceptable for automated actions; a concrete "
            "mitigation would be group-specific threshold calibration or adding explicit city-tier fairness constraints during post-processing."
        ),
    ]
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "modelling_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    return {
        "champion_name": champion_name,
        "champion_metrics": champion_metrics,
        "risk_threshold": risk_threshold,
    }


if __name__ == "__main__":
    res = train_and_evaluate()
    print("Champion:", res["champion_name"], "RISK_THRESHOLD:", res["risk_threshold"])
    print("Champion test metrics:", res["champion_metrics"])
