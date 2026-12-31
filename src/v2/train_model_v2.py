"""Train & compare LogReg vs XGBoost vs LightGBM on PulseCheck v2 with:
- 5-fold StratifiedGroupKFold (repo_id grouped, zero entity leakage)
- Future-time holdout (2026-07-01, matching v1 for strict Before-vs-After)
- Out-of-fold Platt probability calibration (verified via Brier score & curve)
- Slice evaluation by star_tier and primary_language
- SHAP global summary plot + lightweight live explanation bundle
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.v2.build_features_v2 import FEATURE_COLS_V2

warnings.filterwarnings("ignore")

FEATURES_PARQUET = Path("data/v2/features_v2.parquet")
PLOTS_DIR = Path("data/v2_plots")
MODEL_V2_PATH = Path("models/churn_model_v2.joblib")
METRICS_JSON = Path("data/v2/metrics_v2.json")
TIER_ORDER = ["micro", "small", "medium", "large"]

# Human-readable labels for live SHAP top-3 explanations
FEATURE_LABELS = {
    "commits_30d": "Commits (30d)",
    "commits_90d": "Commits (90d)",
    "commits_180d": "Commits (180d)",
    "human_commits_30d": "Human commits (30d)",
    "human_commits_90d": "Human commits (90d)",
    "human_commits_180d": "Human commits (180d)",
    "bot_commit_share_90d": "Bot commit share",
    "contributors_90d": "Contributors (90d)",
    "human_contributors_90d": "Human contributors (90d)",
    "human_contributors_180d": "Human contributors (180d)",
    "bus_factor_top1_90d": "Bus factor (top-1 share)",
    "days_since_last_commit": "Days since last commit",
    "days_since_last_human_commit": "Days since last human commit",
    "commit_trend_ratio": "Commit trend ratio",
    "human_recent_share_90d": "Recent 90d share of 180d",
    "prs_opened_90d": "PRs opened (90d)",
    "prs_merged_90d": "PRs merged (90d)",
    "pr_merge_rate_90d": "PR merge rate (90d)",
    "issues_opened_90d": "Issues opened (90d)",
    "issues_closed_90d": "Issues closed (90d)",
    "issue_close_ratio_90d": "Issue close ratio (90d)",
    "releases_180d": "Releases (180d)",
    "has_response_data_90d": "Has issue response data",
    "median_first_response_h_90d": "Median first response (h)",
}


def make_model(name: str):
    if name == "LogisticRegression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ])
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=220,
            learning_rate=0.04,
            max_depth=3,
            min_child_weight=12,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=3.0,
            eval_metric="aucpr",
            random_state=42,
            n_jobs=2,
        )
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=10,
            max_depth=3,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=3.0,
            random_state=42,
            verbose=-1,
            n_jobs=2,
        )
    raise ValueError(name)


def fit_platt_calibrator(oof_probs: np.ndarray, y: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    p = np.clip(oof_probs, eps, 1 - eps)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    cal = LogisticRegression(C=10.0, max_iter=1000)
    cal.fit(logits, y)
    return cal


def apply_platt(cal: LogisticRegression, probs: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p = np.clip(probs, eps, 1 - eps)
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1]


def evaluate_target(train_df: pd.DataFrame, test_df: pd.DataFrame, target: str) -> tuple[dict, dict, dict]:
    X_tr_all = train_df[FEATURE_COLS_V2].to_numpy(dtype=float)
    y_tr_all = train_df[target].to_numpy(dtype=int)
    groups = train_df["repo_id"].to_numpy()

    X_te = test_df[FEATURE_COLS_V2].to_numpy(dtype=float)
    y_te = test_df[target].to_numpy(dtype=int)

    seen_repos = set(train_df["repo_id"].unique())
    unseen_mask = ~test_df["repo_id"].isin(seen_repos)

    sgkf = StratifiedGroupKFold(n_splits=5)
    summary: dict[str, dict] = {}
    fitted_models: dict[str, object] = {}
    test_probs: dict[str, np.ndarray] = {}
    oof_probs_map: dict[str, np.ndarray] = {}

    for name in ["LogisticRegression", "XGBoost", "LightGBM"]:
        tr_aps, va_aps = [], []
        oof = np.zeros(len(y_tr_all))

        for tr_idx, va_idx in sgkf.split(X_tr_all, y_tr_all, groups):
            m = make_model(name)
            m.fit(X_tr_all[tr_idx], y_tr_all[tr_idx])
            p_tr = m.predict_proba(X_tr_all[tr_idx])[:, 1]
            p_va = m.predict_proba(X_tr_all[va_idx])[:, 1]
            tr_aps.append(average_precision_score(y_tr_all[tr_idx], p_tr))
            va_aps.append(average_precision_score(y_tr_all[va_idx], p_va))
            oof[va_idx] = p_va

        final_m = make_model(name)
        final_m.fit(X_tr_all, y_tr_all)
        p_te_raw = final_m.predict_proba(X_te)[:, 1]

        cal = fit_platt_calibrator(oof, y_tr_all)
        p_te_cal = apply_platt(cal, p_te_raw)

        unseen_ap = (
            float(average_precision_score(y_te[unseen_mask], p_te_cal[unseen_mask]))
            if y_te[unseen_mask].sum() > 0
            else float("nan")
        )

        summary[name] = {
            "cv_train_ap": float(np.mean(tr_aps)),
            "cv_val_ap_mean": float(np.mean(va_aps)),
            "cv_val_ap_std": float(np.std(va_aps)),
            "cv_oof_ap": float(average_precision_score(y_tr_all, oof)),
            "cv_oof_brier_raw": float(brier_score_loss(y_tr_all, oof)),
            "holdout_ap": float(average_precision_score(y_te, p_te_cal)),
            "holdout_brier_raw": float(brier_score_loss(y_te, p_te_raw)),
            "holdout_brier_cal": float(brier_score_loss(y_te, p_te_cal)),
            "unseen_n": int(unseen_mask.sum()),
            "unseen_pos": int(y_te[unseen_mask].sum()),
            "unseen_ap": unseen_ap,
        }
        fitted_models[name] = (final_m, cal)
        test_probs[name] = p_te_cal
        oof_probs_map[name] = oof

    return summary, fitted_models, {"test_probs": test_probs, "oof_probs": oof_probs_map}


def compute_shap_values(model_name: str, model, X_df: pd.DataFrame) -> np.ndarray:
    X_arr = X_df[FEATURE_COLS_V2].to_numpy(dtype=float)
    if model_name in {"XGBoost", "LightGBM"}:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_arr)
        if isinstance(sv, list):
            sv = sv[1]
        return np.asarray(sv)
    # LogisticRegression pipeline
    imp = model.named_steps["imputer"]
    sc = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    X_proc = sc.transform(imp.transform(X_arr))
    explainer = shap.LinearExplainer(clf, X_proc)
    return np.asarray(explainer.shap_values(X_proc))


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PARQUET)
    train_df = df[df["cutoff_date"] < "2026-07-01"].copy().reset_index(drop=True)
    test_df = df[df["cutoff_date"] == "2026-07-01"].copy().reset_index(drop=True)

    print(f"Train rows: {len(train_df):,} (repos={train_df['repo_id'].nunique():,}) | "
          f"Holdout 2026-07-01 rows: {len(test_df):,} (repos={test_df['repo_id'].nunique():,})")

    # 1. Apples-to-apples check on old v1 label
    print("\n=== TARGET A: went_quiet_v1 (apples-to-apples vs v1 0.556) ===")
    v1_sum, _, _ = evaluate_target(train_df, test_df, "went_quiet_v1")
    for name, r in v1_sum.items():
        print(
            f"  {name:18s} | CV OOF AP={r['cv_oof_ap']:.3f} | "
            f"Holdout AP={r['holdout_ap']:.3f} | Brier={r['holdout_brier_cal']:.3f} | "
            f"Unseen(n={r['unseen_n']}, pos={r['unseen_pos']}) AP={r['unseen_ap']:.3f}"
        )

    # 2. Primary v2 target (human commits + human merged PRs)
    print("\n=== TARGET B: went_quiet_human (PulseCheck v2 primary label) ===")
    v2_sum, v2_models, v2_preds = evaluate_target(train_df, test_df, "went_quiet_human")
    base_ap_train = float(average_precision_score(train_df["went_quiet_human"], train_df["days_since_last_human_commit"]))
    base_ap_test = float(average_precision_score(test_df["went_quiet_human"], test_df["days_since_last_human_commit"]))
    base_v1_rec = float(average_precision_score(test_df["went_quiet_human"], test_df["days_since_last_commit"]))
    print(f"  Baseline (days_since_commit)       | Holdout AP={base_v1_rec:.3f}")
    print(f"  Baseline (days_since_human_commit) | CV AP={base_ap_train:.3f} | Holdout AP={base_ap_test:.3f}")
    for name, r in v2_sum.items():
        print(
            f"  {name:18s} | Train AP={r['cv_train_ap']:.3f} | Val AP={r['cv_val_ap_mean']:.3f}±{r['cv_val_ap_std']:.3f} | "
            f"OOF AP={r['cv_oof_ap']:.3f} | Holdout AP={r['holdout_ap']:.3f} | "
            f"Brier raw={r['holdout_brier_raw']:.3f} cal={r['holdout_brier_cal']:.3f} | "
            f"Unseen(n={r['unseen_n']}, pos={r['unseen_pos']}) AP={r['unseen_ap']:.3f}"
        )

    # Pick winner by 5-fold Group CV OOF PR-AUC
    winner_name = max(v2_sum.keys(), key=lambda n: v2_sum[n]["cv_oof_ap"])
    winner_model, winner_cal = v2_models[winner_name]
    p_win_test = v2_preds["test_probs"][winner_name]
    y_test = test_df["went_quiet_human"].to_numpy(dtype=int)
    print(f"\n>>> Winner (by 5-fold StratifiedGroupKFold OOF PR-AUC): {winner_name} "
          f"(OOF={v2_sum[winner_name]['cv_oof_ap']:.3f}, Holdout={v2_sum[winner_name]['holdout_ap']:.3f})")

    # Threshold report (30% and 60% badge boundaries)
    for thr in [0.30, 0.60]:
        pred_bin = (p_win_test >= thr).astype(int)
        cm = confusion_matrix(y_test, pred_bin).tolist()
        print(
            f"  thr >= {thr:.2f} | Precision={precision_score(y_test, pred_bin, zero_division=0):.3f} | "
            f"Recall={recall_score(y_test, pred_bin, zero_division=0):.3f} | CM={cm}"
        )

    # 3. PR Curve (2026-07-01 holdout)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    PrecisionRecallDisplay.from_predictions(
        y_test, test_df["days_since_last_human_commit"],
        name=f"days_since_human (AP={base_ap_test:.3f})", ax=ax, linestyle="--"
    )
    for name in ["LogisticRegression", "XGBoost", "LightGBM"]:
        PrecisionRecallDisplay.from_predictions(
            y_test, v2_preds["test_probs"][name],
            name=f"{name} (AP={v2_sum[name]['holdout_ap']:.3f})", ax=ax
        )
    ax.set_title(f"PulseCheck v2 PR Curve — 2026-07-01 Holdout (n={len(y_test)}, pos={y_test.sum()})", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_pr_curve_2026.png", dpi=150)
    plt.close()

    # 4. Calibration Curve (raw vs Platt-calibrated winner on holdout)
    p_win_raw = winner_model.predict_proba(test_df[FEATURE_COLS_V2].to_numpy(dtype=float))[:, 1]
    frac_raw, mean_raw = calibration_curve(y_test, p_win_raw, n_bins=8, strategy="quantile")
    frac_cal, mean_cal = calibration_curve(y_test, p_win_test, n_bins=8, strategy="quantile")

    plt.figure(figsize=(6.5, 5.2))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.plot(mean_raw, frac_raw, "o-", label=f"Raw {winner_name} (Brier={brier_score_loss(y_test, p_win_raw):.3f})")
    plt.plot(mean_cal, frac_cal, "s-", label=f"Calibrated {winner_name} (Brier={brier_score_loss(y_test, p_win_test):.3f})")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Observed Quiet Rate")
    plt.title(f"Probability Calibration — 2026-07-01 Holdout ({winner_name})", fontweight="bold")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_calibration_curve.png", dpi=150)
    plt.close()

    # 5. Slice Evaluation (by star_tier and primary_language)
    slice_rows = []
    eval_df = test_df.copy()
    eval_df["pred"] = p_win_test
    for col, order in [("star_tier", TIER_ORDER), ("primary_language", sorted(eval_df["primary_language"].unique()))]:
        for val in order:
            s = eval_df[eval_df[col] == val]
            if len(s) < 5 or s["went_quiet_human"].nunique() < 2:
                continue
            ap = average_precision_score(s["went_quiet_human"], s["pred"])
            br = brier_score_loss(s["went_quiet_human"], s["pred"])
            slice_rows.append({"slice_type": col, "slice": val, "n": len(s), "pos": int(s["went_quiet_human"].sum()), "pr_auc": round(ap, 3), "brier": round(br, 3)})

    slice_df = pd.DataFrame(slice_rows)
    print("\n=== SLICE EVALUATION (2026-07-01 Holdout) ===")
    print(slice_df.to_string(index=False))

    if not slice_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
        t_sl = slice_df[slice_df["slice_type"] == "star_tier"]
        l_sl = slice_df[slice_df["slice_type"] == "primary_language"].sort_values("pr_auc", ascending=False)
        axes[0].bar(t_sl["slice"], t_sl["pr_auc"], color="#0ea5e9", width=0.6)
        axes[0].axhline(v2_sum[winner_name]["holdout_ap"], color="#ef4444", linestyle="--", label=f"Overall ({v2_sum[winner_name]['holdout_ap']:.3f})")
        axes[0].set_ylim(0, 1.0)
        axes[0].set_title("PR-AUC by Star Tier", fontweight="bold")
        axes[0].legend(fontsize=8)
        for i, (_, r) in enumerate(t_sl.iterrows()):
            axes[0].text(i, r["pr_auc"] + 0.025, f"{r['pr_auc']:.2f}\n(n={int(r['n'])})", ha="center", fontsize=8)

        axes[1].bar(l_sl["slice"], l_sl["pr_auc"], color="#6366f1", width=0.6)
        axes[1].axhline(v2_sum[winner_name]["holdout_ap"], color="#ef4444", linestyle="--", label=f"Overall ({v2_sum[winner_name]['holdout_ap']:.3f})")
        axes[1].set_ylim(0, 1.0)
        axes[1].set_title("PR-AUC by Language", fontweight="bold")
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].legend(fontsize=8)
        for i, (_, r) in enumerate(l_sl.iterrows()):
            axes[1].text(i, r["pr_auc"] + 0.025, f"{r['pr_auc']:.2f}\n(n={int(r['n'])})", ha="center", fontsize=8)

        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "v2_slice_performance.png", dpi=150)
        plt.close()

    # 6. SHAP Global Summary Plot
    sv_test = compute_shap_values(winner_name, winner_model, test_df)
    X_plot = test_df[FEATURE_COLS_V2].rename(columns=FEATURE_LABELS)
    plt.figure(figsize=(9, 6.2))
    shap.summary_plot(sv_test, X_plot, show=False, max_display=14)
    plt.title(f"SHAP Feature Drivers — {winner_name} (2026-07-01 Holdout)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Compute medians for live feature imputation sanity
    medians = train_df[FEATURE_COLS_V2].median().to_dict()

    # Save v2 artifact (compatible with fast live SHAP explanation!)
    artifact = {
        "version": "2.0",
        "model_name": winner_name,
        "model": winner_model,
        "calibrator": winner_cal,
        "feature_cols": FEATURE_COLS_V2,
        "feature_labels": FEATURE_LABELS,
        "feature_medians": medians,
        "holdout_pr_auc": v2_sum[winner_name]["holdout_ap"],
        "cv_oof_pr_auc": v2_sum[winner_name]["cv_oof_ap"],
        "holdout_brier": v2_sum[winner_name]["holdout_brier_cal"],
        "train_rows": int(len(train_df)),
        "train_repos": int(train_df["repo_id"].nunique()),
    }
    joblib.dump(artifact, MODEL_V2_PATH)
    print(f"\nSaved v2 artifact ({winner_name}) to {MODEL_V2_PATH} ({MODEL_V2_PATH.stat().st_size / 1024:.1f} KB)")

    metrics_out = {
        "train_rows": int(len(train_df)),
        "train_repos": int(train_df["repo_id"].nunique()),
        "holdout_rows": int(len(test_df)),
        "holdout_repos": int(test_df["repo_id"].nunique()),
        "holdout_pos_human": int(y_test.sum()),
        "holdout_pos_v1": int(test_df["went_quiet_v1"].sum()),
        "winner": winner_name,
        "v1_label_results": v1_sum,
        "v2_label_results": v2_sum,
        "baselines_v2": {"days_since_commit": base_v1_rec, "days_since_human_commit": base_ap_test},
        "slices": slice_rows,
    }
    METRICS_JSON.write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON to {METRICS_JSON}")


if __name__ == "__main__":
    main()
