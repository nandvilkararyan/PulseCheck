from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURES_CSV = Path("data/features.csv")
PLOTS_DIR = Path("data/eda_plots")
MODEL_PATH = Path("models/churn_model.joblib")

FEATURE_COLS = [
    "commits_30d",
    "commits_90d",
    "commits_180d",
    "contributors_30d",
    "contributors_90d",
    "contributors_180d",
    "days_since_last_commit",
    "open_issues_at_cutoff",
    "open_prs_at_cutoff",
    "issues_opened_90d",
    "issues_closed_90d",
    "issue_close_ratio_90d",
    "commit_trend_ratio",
]


def make_logreg(balanced: bool = True) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced" if balanced else None,
            random_state=42,
        )),
    ])


def make_xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=1,
    )


def evaluate_cv(train_df: pd.DataFrame) -> dict:
    X = train_df[FEATURE_COLS].values
    y = train_df["went_quiet"].values
    groups = train_df["repo_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5)

    results = {}
    for model_name in ["LogReg", "XGBoost"]:
        fold_val_aps = []
        fold_train_aps = []
        oof_preds = np.zeros(len(y))

        for tr_idx, va_idx in sgkf.split(X, y, groups):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            if model_name == "LogReg":
                model = make_logreg(balanced=True)
            else:
                n_pos = int(y_tr.sum())
                n_neg = len(y_tr) - n_pos
                spw = n_neg / n_pos if n_pos > 0 else 1.0
                model = make_xgb(scale_pos_weight=spw)

            model.fit(X_tr, y_tr)
            p_tr = model.predict_proba(X_tr)[:, 1]
            p_va = model.predict_proba(X_va)[:, 1]

            fold_train_aps.append(average_precision_score(y_tr, p_tr))
            fold_val_aps.append(average_precision_score(y_va, p_va))
            oof_preds[va_idx] = p_va

        results[model_name] = {
            "train_mean": float(np.mean(fold_train_aps)),
            "val_mean": float(np.mean(fold_val_aps)),
            "val_std": float(np.std(fold_val_aps)),
            "oof_ap": float(average_precision_score(y, oof_preds)),
        }

    baseline_ap_2025 = float(average_precision_score(y, train_df["days_since_last_commit"].values))
    results["Baseline_Recency_2025"] = baseline_ap_2025
    return results


def print_threshold_report(name: str, y_true: np.ndarray, probs: np.ndarray) -> None:
    print(f"\n[{name}] Threshold Checks on 2026-07-01:")
    for thr in [0.30, 0.60]:
        preds = (probs >= thr).astype(int)
        cm = confusion_matrix(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        print(f"  Threshold >= {thr:.2f} | Precision={prec:.3f} | Recall={rec:.3f} | CM [[TN,FP],[FN,TP]]={cm.tolist()}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_CSV)
    train_df = df[df["cutoff_date"].isin(["2025-01-01", "2025-07-01"])].copy().reset_index(drop=True)
    test_df = df[df["cutoff_date"] == "2026-07-01"].copy().reset_index(drop=True)

    X_train = train_df[FEATURE_COLS].values
    y_train = train_df["went_quiet"].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["went_quiet"].values

    # Unseen-only mask for 2026-07-01
    seen_repos = set(train_df["repo_id"].unique())
    unseen_mask = ~test_df["repo_id"].isin(seen_repos)
    y_unseen = y_test[unseen_mask]

    # 1. Group-aware 5-fold CV on 2025 data
    print("=== 1. 5-FOLD STRATIFIED GROUP CV (2025 DATA, n=204) ===")
    cv_res = evaluate_cv(train_df)
    print(f"Baseline (days_since_last_commit) PR-AUC: {cv_res['Baseline_Recency_2025']:.3f}")
    for m in ["LogReg", "XGBoost"]:
        r = cv_res[m]
        print(
            f"{m:8s} | Train PR-AUC: {r['train_mean']:.3f} | "
            f"Val PR-AUC: {r['val_mean']:.3f} ± {r['val_std']:.3f} | "
            f"OOF PR-AUC: {r['oof_ap']:.3f}"
        )

    # 2. Fit final models on all 2025 data
    logreg = make_logreg(balanced=True)
    logreg.fit(X_train, y_train)
    p_test_lr = logreg.predict_proba(X_test)[:, 1]

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    xgb = make_xgb(scale_pos_weight=n_neg / n_pos)
    xgb.fit(X_train, y_train)
    p_test_xgb = xgb.predict_proba(X_test)[:, 1]

    p_test_base = test_df["days_since_last_commit"].values

    # 3. Inspect coefficients & feature importances
    print("\n=== 2. LOGISTIC REGRESSION COEFFICIENTS (standardized) ===")
    coefs = pd.Series(logreg.named_steps["clf"].coef_[0], index=FEATURE_COLS).sort_values(ascending=False)
    print(coefs.round(3).to_string())

    print("\n=== 3. XGBOOST FEATURE IMPORTANCES ===")
    imps = pd.Series(xgb.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(imps.round(3).to_string())

    # 4. Future Holdout Comparison (2026-07-01)
    ap_lr = average_precision_score(y_test, p_test_lr)
    ap_xgb = average_precision_score(y_test, p_test_xgb)
    ap_base = average_precision_score(y_test, p_test_base)

    ap_lr_unseen = average_precision_score(y_unseen, p_test_lr[unseen_mask]) if y_unseen.sum() > 0 else float("nan")
    ap_xgb_unseen = average_precision_score(y_unseen, p_test_xgb[unseen_mask]) if y_unseen.sum() > 0 else float("nan")

    print("\n=== 4. FUTURE HOLDOUT (2026-07-01) COMPARISON ===")
    print(f"All 86 repos (positives={y_test.sum()}):")
    print(f"  Baseline (days_since_last_commit): PR-AUC = {ap_base:.3f}")
    print(f"  LogisticRegression (balanced):     PR-AUC = {ap_lr:.3f}")
    print(f"  XGBoost (scale_pos_weight={n_neg/n_pos:.2f}):   PR-AUC = {ap_xgb:.3f}")
    print(f"\nUnseen-only repos (n={unseen_mask.sum()}, positives={y_unseen.sum()}):")
    print(f"  LogisticRegression: PR-AUC = {ap_lr_unseen:.3f}")
    print(f"  XGBoost:            PR-AUC = {ap_xgb_unseen:.3f}")

    # Threshold checks
    print_threshold_report("LogisticRegression", y_test, p_test_lr)
    print_threshold_report("XGBoost", y_test, p_test_xgb)

    # 5. Plot PR Curve
    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(
        y_test, p_test_base, name=f"days_since_last_commit (AP={ap_base:.3f})", ax=ax
    )
    PrecisionRecallDisplay.from_predictions(
        y_test, p_test_lr, name=f"LogisticRegression (AP={ap_lr:.3f})", ax=ax
    )
    PrecisionRecallDisplay.from_predictions(
        y_test, p_test_xgb, name=f"XGBoost (AP={ap_xgb:.3f})", ax=ax
    )
    ax.set_title("Precision-Recall Curve — 2026-07-01 Holdout (n=86, 10 quiet)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    pr_path = PLOTS_DIR / "pr_curve_2026.png"
    plt.savefig(pr_path, dpi=150)
    plt.close()
    print(f"\nSaved PR curve to {pr_path}")

    # 6. Pick winner by CV OOF PR-AUC (more reliable than 10-positive test set)
    if cv_res["XGBoost"]["oof_ap"] >= cv_res["LogReg"]["oof_ap"]:
        winner_name = "XGBoost"
        winner_model = xgb
    else:
        winner_name = "LogisticRegression"
        winner_model = logreg

    artifact = {
        "model": winner_model,
        "model_name": winner_name,
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved winning model ({winner_name}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()