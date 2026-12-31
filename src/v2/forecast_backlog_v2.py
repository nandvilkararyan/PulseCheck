"""PulseCheck v2 backlog forecasting across 20 diverse repos (all star tiers)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

WEEKLY_PARQUET = Path("data/v2/weekly_metrics_v2.parquet")
PLOTS_DIR = Path("data/v2_plots")
OUT_JSON = Path("data/v2/forecast_v2.json")
HORIZON = 12
TIER_ORDER = ["micro", "small", "medium", "large"]


def adf_p(s: pd.Series) -> float:
    c = s.dropna()
    if c.nunique() <= 1:
        return 1.0
    return float(adfuller(c)[1])


def best_arima(train: pd.Series, d: int):
    best_aic, best_order, best_fit = float("inf"), (0, d, 0), None
    for p in [0, 1, 2]:
        for q in [0, 1, 2]:
            try:
                fit = ARIMA(train, order=(p, d, q)).fit()
                if fit.aic < best_aic:
                    best_aic, best_order, best_fit = fit.aic, (p, d, q), fit
            except Exception:
                continue
    return best_order, best_fit


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    wm = pd.read_parquet(WEEKLY_PARQUET)
    wm["week_start"] = pd.to_datetime(wm["week_start"])

    # Pick up to 5 variable-backlog repos per star tier (up to 20 diverse repos)
    stats = wm.groupby(["repo_id", "full_name", "star_tier"])["backlog_index"].agg(std="std", max_val="max").reset_index()
    stats = stats[(stats["std"] > 1.0) & (stats["max_val"] >= 5)]

    picked = []
    for tier in TIER_ORDER:
        t_df = stats[stats["star_tier"] == tier].sort_values("std", ascending=False).head(5)
        picked.extend(t_df.to_dict("records"))

    print(f"Forecasting 12-week backlog index across {len(picked)} repos...")
    rows = []
    for item in picked:
        sub = wm[wm["repo_id"] == item["repo_id"]].sort_values("week_start").set_index("week_start")
        s = sub["backlog_index"].astype(float)
        s.index.freq = "7D"
        train, test = s.iloc[:-HORIZON], s.iloc[-HORIZON:]

        p_raw = adf_p(train)
        d = 0 if p_raw < 0.05 else 1
        pers_pred = np.full(HORIZON, train.iloc[-1])
        pers_mae = float(np.mean(np.abs(test.to_numpy() - pers_pred)))

        order, a_fit = best_arima(train, d)
        if a_fit is None:
            continue
        arima_mae = float(np.mean(np.abs(test.to_numpy() - a_fit.get_forecast(HORIZON).predicted_mean.to_numpy())))

        try:
            s_fit = SARIMAX(
                train, order=order, seasonal_order=(1, 0, 1, 13),
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)
            sarima_mae = float(np.mean(np.abs(test.to_numpy() - s_fit.get_forecast(HORIZON).predicted_mean.to_numpy())))
        except Exception:
            sarima_mae = float("nan")

        winner = min(
            [("Persistence", pers_mae), ("ARIMA", arima_mae)] + ([("SARIMA", sarima_mae)] if not np.isnan(sarima_mae) else []),
            key=lambda x: x[1],
        )[0]
        rows.append({
            "repo": item["full_name"],
            "star_tier": item["star_tier"],
            "order": str(order),
            "pers_mae": round(pers_mae, 2),
            "arima_mae": round(arima_mae, 2),
            "sarima_mae": round(sarima_mae, 2) if not np.isnan(sarima_mae) else None,
            "winner": winner,
        })

    res_df = pd.DataFrame(rows)
    print("\n=== V2 12-WEEK FORECAST SUMMARY ===")
    print(res_df.to_string(index=False))
    print("\nWinner counts:")
    print(res_df["winner"].value_counts().to_string())

    # Summary chart: mean/median MAE & winner counts across tiers
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    win_cnts = res_df["winner"].value_counts()
    axes[0].bar(win_cnts.index, win_cnts.values, color=["#64748b", "#0ea5e9", "#f59e0b"][:len(win_cnts)], width=0.55)
    axes[0].set_title(f"Best 12-Week Model Across {len(res_df)} Repos", fontweight="bold")
    axes[0].set_ylabel("Number of Repos Won")
    for i, v in enumerate(win_cnts.values):
        axes[0].text(i, v + 0.15, str(v), ha="center", fontweight="bold")

    med_maes = res_df[["pers_mae", "arima_mae", "sarima_mae"]].median()
    axes[1].bar(["Persistence", "ARIMA", "SARIMA (s=13)"], med_maes.values, color=["#64748b", "#0ea5e9", "#f59e0b"], width=0.55)
    axes[1].set_title("Median 12-Week MAE (Lower is Better)", fontweight="bold")
    axes[1].set_ylabel("Median MAE (issues)")
    for i, v in enumerate(med_maes.values):
        if not np.isnan(v):
            axes[1].text(i, v + 0.15, f"{v:.2f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_forecast_comparison.png", dpi=150)
    plt.close()

    OUT_JSON.write_text(json.dumps({"repos": len(res_df), "results": rows, "winner_counts": win_cnts.to_dict(), "median_mae": med_maes.round(3).to_dict()}, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and v2_forecast_comparison.png")


if __name__ == "__main__":
    main()
