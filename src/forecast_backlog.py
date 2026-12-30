import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
WEEKLY_CSV = Path("data/weekly_metrics.csv")
PLOTS_DIR = Path("data/eda_plots")
HORIZON = 12  # Last 12 weeks held out chronologically


def export_weekly_metrics() -> pd.DataFrame:
    WEEKLY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(DATABASE_URL) as conn:
        query = """
            SELECT
                wm.repo_id,
                r.full_name,
                wm.week_start,
                wm.commits_count,
                wm.active_contributors,
                wm.issues_opened,
                wm.issues_closed,
                wm.prs_opened,
                wm.prs_closed,
                wm.open_backlog_end
            FROM weekly_metrics wm
            JOIN repos r ON r.id = wm.repo_id
            ORDER BY wm.repo_id, wm.week_start;
        """
        df = pd.read_sql(query, conn)
    df.to_csv(WEEKLY_CSV, index=False)
    print(f"Exported {len(df)} rows across {df['repo_id'].nunique()} repos to {WEEKLY_CSV}")
    return df


def pick_top_repos(df: pd.DataFrame, n: int = 5) -> list[str]:
    stats = (
        df.groupby("full_name")["open_backlog_end"]
        .agg(std="std", max_val="max", min_val="min")
        .dropna()
    )
    candidates = stats[(stats["std"] > 2.0) & (stats["max_val"] >= 15)].sort_values(
        "std", ascending=False
    )
    return candidates.head(n).index.tolist()


def adf_pvalue(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.nunique() <= 1:
        return 1.0
    return float(adfuller(clean)[1])


def fit_best_arima(train: pd.Series, d: int = 1):
    best_aic = float("inf")
    best_order = (0, d, 0)
    best_fit = None

    for p in [0, 1, 2]:
        for q in [0, 1, 2]:
            try:
                model = ARIMA(train, order=(p, d, q))
                fit = model.fit()
                if fit.aic < best_aic:
                    best_aic = fit.aic
                    best_order = (p, d, q)
                    best_fit = fit
            except Exception:
                continue
    return best_order, best_fit


def safe_filename(full_name: str) -> str:
    return full_name.replace("/", "__")


def plot_forecast(
    full_name: str,
    train: pd.Series,
    test: pd.Series,
    persistence_pred: np.ndarray,
    arima_mean: pd.Series,
    arima_ci: pd.DataFrame,
    arima_order: tuple,
    arima_mae: float,
    pers_mae: float,
    sarima_mean: pd.Series | None = None,
    sarima_mae: float | None = None,
) -> None:
    plt.figure(figsize=(11, 5))
    # Show last 52 train weeks so the 12-week forecast is easy to read
    train_tail = train.iloc[-52:]
    plt.plot(train_tail.index, train_tail.values, label="Train (open_backlog_end)", color="#1f77b4")
    plt.plot(test.index, test.values, label="Actual (Last 12w)", color="#2ca02c", linewidth=2)
    plt.plot(
        test.index,
        persistence_pred,
        "--",
        label=f"Persistence (MAE={pers_mae:.2f})",
        color="gray",
    )
    plt.plot(
        test.index,
        arima_mean.values,
        label=f"ARIMA{arima_order} (MAE={arima_mae:.2f})",
        color="#ff7f0e",
        linewidth=2,
    )
    plt.fill_between(
        test.index,
        arima_ci.iloc[:, 0].values,
        arima_ci.iloc[:, 1].values,
        color="#ff7f0e",
        alpha=0.2,
        label="ARIMA 95% CI",
    )
    if sarima_mean is not None and sarima_mae is not None:
        plt.plot(
            test.index,
            sarima_mean.values,
            linestyle="-.",
            label=f"SARIMA (1,0,1,13) (MAE={sarima_mae:.2f})",
            color="#d62728",
            linewidth=1.8,
        )

    plt.title(f"12-Week Open Backlog Forecast — {full_name}")
    plt.xlabel("Week Start")
    plt.ylabel("Open Issues")
    plt.legend(loc="best")
    plt.tight_layout()
    out_path = PLOTS_DIR / f"arima_forecast_{safe_filename(full_name)}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_seasonal_diagnostics(full_name: str, train: pd.Series, period: int = 13) -> None:
    # 1. Seasonal Decomposition
    decomp = seasonal_decompose(train, model="additive", period=period)
    fig = decomp.plot()
    fig.set_size_inches(10, 7)
    fig.suptitle(f"Seasonal Decomposition (period={period}w) — {full_name}", y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"seasonal_decomp_{safe_filename(full_name)}.png", dpi=150)
    plt.close()

    # 2. ACF / PACF on 1st-differenced train series
    diff_train = train.diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(diff_train, lags=26, ax=axes[0], title=f"ACF (1st diff) — {full_name}")
    plot_pacf(diff_train, lags=26, ax=axes[1], title=f"PACF (1st diff) — {full_name}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"acf_pacf_{safe_filename(full_name)}.png", dpi=150)
    plt.close()


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = export_weekly_metrics()
    df["week_start"] = pd.to_datetime(df["week_start"])

    repos = pick_top_repos(df, n=5)
    print(f"\nSelected 5 repos with active, varying backlogs: {repos}\n")

    summary_rows = []
    for i, full_name in enumerate(repos):
        sub = df[df["full_name"] == full_name].sort_values("week_start").set_index("week_start")
        series = sub["open_backlog_end"].astype(float)
        # Ensure explicit weekly frequency for statsmodels
        series.index.freq = pd.infer_freq(series.index) or "W-MON"

        train = series.iloc[:-HORIZON]
        test = series.iloc[-HORIZON:]

        # Stationarity checks (ADF test)
        p_raw = adf_pvalue(train)
        p_diff1 = adf_pvalue(train.diff())

        # Persistence baseline
        pers_pred = np.full(HORIZON, train.iloc[-1])
        pers_mae = float(np.mean(np.abs(test.values - pers_pred)))

        # ARIMA selected by lowest AIC on train ONLY
        d_order = 0 if p_raw < 0.05 else 1
        best_order, arima_fit = fit_best_arima(train, d=d_order)
        fc = arima_fit.get_forecast(steps=HORIZON)
        arima_mean = fc.predicted_mean
        arima_ci = fc.conf_int(alpha=0.05)
        arima_mae = float(np.mean(np.abs(test.values - arima_mean.values)))

        # Fit SARIMA + diagnostic plots on the first (most variable) repo
        sarima_mean = None
        sarima_mae = None
        if i == 0:
            plot_seasonal_diagnostics(full_name, train, period=13)
            sarima_model = SARIMAX(
                train,
                order=best_order,
                seasonal_order=(1, 0, 1, 13),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            sarima_fit = sarima_model.fit(disp=False)
            sarima_fc = sarima_fit.get_forecast(steps=HORIZON)
            sarima_mean = sarima_fc.predicted_mean
            sarima_mae = float(np.mean(np.abs(test.values - sarima_mean.values)))

        plot_forecast(
            full_name=full_name,
            train=train,
            test=test,
            persistence_pred=pers_pred,
            arima_mean=arima_mean,
            arima_ci=arima_ci,
            arima_order=best_order,
            arima_mae=arima_mae,
            pers_mae=pers_mae,
            sarima_mean=sarima_mean,
            sarima_mae=sarima_mae,
        )

        summary_rows.append({
            "repo": full_name,
            "adf_p_raw": round(p_raw, 4),
            "adf_p_diff1": round(p_diff1, 4),
            "arima_order": str(best_order),
            "pers_mae": round(pers_mae, 2),
            "arima_mae": round(arima_mae, 2),
            "sarima_mae": round(sarima_mae, 2) if sarima_mae is not None else "-",
            "winner": (
                "SARIMA"
                if (sarima_mae is not None and sarima_mae < min(arima_mae, pers_mae))
                else ("ARIMA" if arima_mae < pers_mae else "Persistence")
            ),
        })

    print("=== STEP 7: 12-WEEK BACKLOG FORECAST SUMMARY ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved forecast & diagnostic plots to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()