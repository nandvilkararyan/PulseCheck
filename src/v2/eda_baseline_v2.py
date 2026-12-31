"""PulseCheck v2 EDA and baselines — saves curated plots to data/v2_plots/."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

FEATURES_PARQUET = Path("data/v2/features_v2.parquet")
PLOTS_DIR = Path("data/v2_plots")
TIER_ORDER = ["micro", "small", "medium", "large"]

CORE_CORR_COLS = [
    "commits_90d",
    "human_commits_90d",
    "bot_commit_share_90d",
    "human_contributors_90d",
    "bus_factor_top1_90d",
    "days_since_last_commit",
    "days_since_last_human_commit",
    "human_recent_share_90d",
    "prs_merged_90d",
    "pr_merge_rate_90d",
    "issues_opened_90d",
    "issue_close_ratio_90d",
    "releases_180d",
]


def eval_target(name: str, sub: pd.DataFrame, target: str) -> None:
    y = sub[target].to_numpy()
    pos_rate = y.mean()
    print(f"\n--- {name} | target={target} (n={len(sub)}, pos={y.sum()}, rate={pos_rate:.3f}) ---")
    print(f"  [Dummy: always 0]              Acc={accuracy_score(y, np.zeros_like(y)):.3f} (catches 0/{y.sum()})")
    rule = (sub["commits_90d"] < 5).astype(int).to_numpy()
    cm = confusion_matrix(y, rule).tolist()
    print(f"  [Rule: commits_90d < 5]        CM={cm}")
    rep = classification_report(y, rule, output_dict=True, zero_division=0)["1"]
    print(f"                                 Precision={rep['precision']:.3f} Recall={rep['recall']:.3f} F1={rep['f1-score']:.3f}")
    print(f"  [Random baseline]              PR-AUC={pos_rate:.3f}")
    print(f"  [1-feat: -commits_90d]         PR-AUC={average_precision_score(y, -sub['commits_90d']):.3f}")
    print(f"  [1-feat: days_since_commit]    PR-AUC={average_precision_score(y, sub['days_since_last_commit']):.3f}")
    print(f"  [1-feat: days_since_human]     PR-AUC={average_precision_score(y, sub['days_since_last_human_commit']):.3f}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    df = pd.read_parquet(FEATURES_PARQUET)

    print("=== V2 DATASET OVERVIEW ===")
    print(f"Total rows: {len(df):,} | Unique repos: {df['repo_id'].nunique():,}")
    print(f"Cutoffs: {sorted(df['cutoff_date'].unique())}")

    # 1. Class balance by cutoff, star tier, language
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    by_cut = df.groupby("cutoff_date")[["went_quiet_v1", "went_quiet_human"]].mean() * 100
    by_cut.plot(kind="bar", ax=axes[0], color=["#64748b", "#ef4444"], width=0.72)
    axes[0].set_title("Quiet Rate by Cutoff Date (%)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("% Went Quiet (next 90d)")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(["v1 (0 commits)", "v2 (0 human + 0 PRs)"], fontsize=8)

    tiers = [t for t in TIER_ORDER if t in df["star_tier"].unique()]
    by_tier = df.groupby("star_tier")[["went_quiet_v1", "went_quiet_human"]].mean().loc[tiers] * 100
    by_tier.plot(kind="bar", ax=axes[1], color=["#64748b", "#ef4444"], width=0.72)
    axes[1].set_title("Quiet Rate by Star Tier (%)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(["v1", "v2"], fontsize=8)

    by_lang = (
        df.groupby("primary_language")[["went_quiet_v1", "went_quiet_human"]]
        .mean()
        .sort_values("went_quiet_human", ascending=False)
        * 100
    )
    by_lang.plot(kind="bar", ax=axes[2], color=["#64748b", "#ef4444"], width=0.72)
    axes[2].set_title("Quiet Rate by Language (%)", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].legend(["v1", "v2"], fontsize=8)

    fig.suptitle("PulseCheck v2 Cohort Class Balance (Zero Outcome-Based Sampling)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_class_balance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Bot distortion across star tiers
    bot_only = df[(df["commits_90d"] >= 1) & (df["human_commits_90d"] == 0)]
    bot_high = df[df["bot_commit_share_90d"] >= 0.5]
    print(f"\nBot distortion: {len(bot_only):,} bot-only cutoffs ({len(bot_only)/len(df)*100:.2f}%), "
          f"{len(bot_high):,} majority-bot cutoffs ({len(bot_high)/len(df)*100:.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    tier_bot = df.groupby("star_tier")["bot_commit_share_90d"].mean().reindex(tiers) * 100
    axes[0].bar(tier_bot.index, tier_bot.values, color="#f59e0b", width=0.6)
    axes[0].set_title("Avg. Bot Share of Commits (90d) by Star Tier", fontweight="bold")
    axes[0].set_ylabel("Mean Bot Commit Share (%)")
    for i, v in enumerate(tier_bot.values):
        axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    tier_zombie = (
        df.assign(is_bot_only=(df["human_commits_90d"] == 0).astype(int))
        .groupby("star_tier")["is_bot_only"]
        .mean()
        .reindex(tiers)
        * 100
    )
    axes[1].bar(tier_zombie.index, tier_zombie.values, color="#dc2626", width=0.6)
    axes[1].set_title("'Bot-Only' Repos Mistaken as Active in v1 (%)", fontweight="bold")
    axes[1].set_ylabel("% of Eligible Cutoffs")
    for i, v in enumerate(tier_zombie.values):
        axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_bot_distortion.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Key feature separation boxplots (went_quiet_human)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    specs = [
        ("days_since_last_human_commit", "Days Since Last Human Commit"),
        ("human_commits_90d", "Human Commits (90d, outliers hidden)"),
        ("bus_factor_top1_90d", "Bus Factor (Top-1 Author Share)"),
        ("pr_merge_rate_90d", "PR Merge Rate (90d)"),
    ]
    for ax, (col, title) in zip(axes.ravel(), specs):
        sns.boxplot(data=df, x="went_quiet_human", y=col, ax=ax, showfliers=False, palette=["#22c55e", "#ef4444"], hue="went_quiet_human", legend=False)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("went_quiet_human (0 = active, 1 = quiet)")
    fig.suptitle("v2 Feature Separation — Active vs. Quiet Repos", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_feature_separation.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Correlation matrix
    corr = df[CORE_CORR_COLS].corr()
    plt.figure(figsize=(11, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8})
    plt.title("PulseCheck v2 Core Feature Correlation Matrix", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_correlation_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Medians & Baselines
    print("\n=== MEDIANS BY went_quiet_human (0=active, 1=quiet) ===")
    med = df.groupby("went_quiet_human")[CORE_CORR_COLS].median().T
    med.columns = ["active_0", "quiet_1"]
    print(med.round(3).to_string())

    train_df = df[df["cutoff_date"] < "2026-07-01"]
    hold_df = df[df["cutoff_date"] == "2026-07-01"]
    eval_target("Train (2025-Q1 .. 2026-Q2)", train_df, "went_quiet_human")
    eval_target("Holdout (2026-07-01)", hold_df, "went_quiet_human")
    eval_target("Holdout (2026-07-01, v1 label)", hold_df, "went_quiet_v1")

    print(f"\nSaved v2 EDA plots to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
