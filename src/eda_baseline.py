from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

FEATURES_CSV = Path("data/features.csv")
REPOS_CSV = Path("data/repos_list.csv")
PLOTS_DIR = Path("data/eda_plots")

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


def evaluate_baselines(name: str, subset: pd.DataFrame) -> None:
    y_true = subset["went_quiet"].values
    pos_rate = y_true.mean()

    print(f"\n--- Baseline Evaluation: {name} (n={len(subset)}, positives={y_true.sum()}, rate={pos_rate:.3f}) ---")

    # 1. Dummy baseline: always predict 0 (healthy)
    dummy_pred = [0] * len(y_true)
    dummy_acc = accuracy_score(y_true, dummy_pred)
    print(f"[Dummy: always 0] Accuracy = {dummy_acc:.3f} (catches 0/{y_true.sum()} quiet repos!)")

    # 2. Hard rule baseline: commits_90d < 5
    rule_pred = (subset["commits_90d"] < 5).astype(int).values
    cm = confusion_matrix(y_true, rule_pred)
    print("\n[Rule: commits_90d < 5] Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(classification_report(y_true, rule_pred, target_names=["active (0)", "quiet (1)"], zero_division=0))

    # 3. Continuous 1-feature ranking baselines (PR-AUC)
    ap_commits = average_precision_score(y_true, -subset["commits_90d"])
    ap_recency = average_precision_score(y_true, subset["days_since_last_commit"])
    print(f"[Random baseline] PR-AUC = {pos_rate:.3f}")
    print(f"[1-feature: -commits_90d]           PR-AUC = {ap_commits:.3f}")
    print(f"[1-feature: days_since_last_commit] PR-AUC = {ap_recency:.3f}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_CSV)

    # Merge bucket from repos_list.csv for sanity checking (NOT a model feature!)
    if REPOS_CSV.exists():
        repos_df = pd.read_csv(REPOS_CSV)
        df = df.merge(repos_df, on="full_name", how="left")

    # 1. Class balance by cutoff
    print("=== 1. CLASS BALANCE BY CUTOFF ===")
    cb = df.groupby("cutoff_date")["went_quiet"].agg(
        total="count", quiet="sum", quiet_rate="mean"
    )
    cb["quiet_rate_pct"] = (cb["quiet_rate"] * 100).round(1)
    print(cb[["total", "quiet", "quiet_rate_pct"]].to_string())

    if "bucket" in df.columns:
        print("\nEligible rows by cutoff_date & sampling bucket:")
        print(pd.crosstab(df["cutoff_date"], df["bucket"]).to_string())

    # 2. Feature separation (medians beat means for skewed counts)
    print("\n=== 2. MEDIAN FEATURE VALUES BY LABEL (0=active, 1=quiet) ===")
    medians = df.groupby("went_quiet")[FEATURE_COLS].median().T
    medians.columns = ["active_0", "quiet_1"]
    print(medians.round(2).to_string())

    # Boxplots for key features
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    plot_feats = [
        "commits_90d",
        "days_since_last_commit",
        "contributors_90d",
        "open_issues_at_cutoff",
    ]
    for ax, feat in zip(axes.ravel(), plot_feats):
        sns.boxplot(data=df, x="went_quiet", y=feat, ax=ax, showfliers=False)
        ax.set_title(f"{feat} (outliers hidden)")
        ax.set_xlabel("went_quiet (0=active, 1=quiet)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "boxplots_key_features.png", dpi=150)
    plt.close()

    # 3. Correlation matrix (check multicollinearity)
    print("\n=== 3. HIGHEST CORRELATED FEATURE PAIRS (|r| >= 0.70) ===")
    corr = df[FEATURE_COLS].corr()
    pairs = []
    for i in range(len(FEATURE_COLS)):
        for j in range(i + 1, len(FEATURE_COLS)):
            c1, c2 = FEATURE_COLS[i], FEATURE_COLS[j]
            r = corr.loc[c1, c2]
            if abs(r) >= 0.70:
                pairs.append((c1, c2, round(r, 3)))
    for c1, c2, r in sorted(pairs, key=lambda x: abs(x[2]), reverse=True):
        print(f"  {c1:25s} <-> {c2:25s} : r = {r}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_matrix.png", dpi=150)
    plt.close()

    # 4. Outliers / sanity
    print("\n=== 4. FEATURE SUMMARY (.describe) ===")
    print(df[FEATURE_COLS].describe(percentiles=[0.5, 0.95]).T[["min", "50%", "95%", "max"]].round(2).to_string())
    # Part C: Baselines on Train (2025) vs Future Holdout (2026-07-01)
    print("\n=== 5. BASELINES ===")
    train_df = df[df["cutoff_date"].isin(["2025-01-01", "2025-07-01"])]
    test_df = df[df["cutoff_date"] == "2026-07-01"]

    evaluate_baselines("Train (2025-01-01 + 2025-07-01)", train_df)
    evaluate_baselines("Future Cutoff (2026-07-01)", test_df)

    print(f"\nSaved plots to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()