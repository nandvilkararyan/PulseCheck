# PulseCheck <a href="https://pulsecheck-k9kl.onrender.com/?repo=nandvilkararyan/PulseCheck"><img src="https://pulsecheck-k9kl.onrender.com/badge/nandvilkararyan/PulseCheck.svg" alt="PulseCheck" align="right" /></a>

**A health check-up for GitHub repositories.** Paste any GitHub link to estimate the chance an active project goes quiet (0 human commits & PR merges) over the next 90 days — complete with bot detection, bus factor, top-3 SHAP drivers, and an embeddable README badge.

**Live demo:** [https://pulsecheck-k9kl.onrender.com/](https://pulsecheck-k9kl.onrender.com/)  
*(Render free tier sleeps after ~15 min idle — first visit after a break takes ~30–50s to wake up.)*

<p align="center">
  <a href="docs/assets/pulsecheck-demo.mp4">
    <img src="docs/assets/pulsecheck-demo.gif" alt="PulseCheck Demo" width="100%" />
  </a>
  <br />
  <sub>Click the preview to open the full 1080p video with audio (<code>docs/assets/pulsecheck-demo.mp4</code>).</sub>
</p>

---

## How It Works

```mermaid
flowchart LR
    subgraph LIVE["Live Web App (Render)"]
        U["Paste GitHub URL"] --> API["FastAPI + GraphQL"]
        API --> M["models/churn_model_v2.joblib"]
        M --> OUT["Risk % · Top-3 SHAP · SVG Badge"]
    end

    subgraph OFFLINE["Offline Pipeline & Research"]
        D["1,199 Repos (SQLite / Parquet / Postgres)"] --> T1["Churn Training (LogReg / XGB / LGBM)"]
        D --> T2["ARIMA / SARIMA (12w Backlog)"]
        D --> T3["LSTM Autoencoder (Kaggle GPU)"]
    end
```

---

## v1 → v2 Scoreboard

| Metric | v1 (201 Repos) | v2 (1,199 Repos Ingested) |
|---|---:|---:|
| Repos ingested → complete → trained | `201 → 201 → 131` | **`1,199 → 858 → 548`** (`2,333` rows) |
| Ingestion | REST (`5,000 req/hr`) | **GraphQL (`0` failures / `1,199`)** |
| Bot commits detected | None | **`22,079` (`9.8%`)** · `54` bot-only zombies |
| Quiet rate across cutoffs | `30.3% → 11.6%` (drift) | **`21.4% – 24.6%`** (steady, 7 quarters) |
| `2026-07-01` PR-AUC (`v1` label) | `0.556` (LogReg) | **`0.632`** (LightGBM) / **`0.628`** (XGB) |
| `2026-07-01` PR-AUC (`human` label) | `0.471` (recency) | **`0.599`** (LogReg*) / **`0.635`** (XGB) |
| Precision at `>= 0.30` / `>= 0.60` | `0.237` / `0.368` | **`0.574`** (`76.3%` recall) / **`0.667`** |
| ARIMA / SARIMA vs. Persistence | `0 / 5` (`0%`) | **`8 / 20` (`40%`)** |
| LSTM Val MSE (train–val gap) | `0.1863` (`0.073`) | **`0.1356`** (**`0.003`**, zero overfit) |

*\*Shipped model is calibrated `LogisticRegression` (`4.9 KB`, 5-fold `StratifiedGroupKFold` OOF winner: `0.519` vs. XGB `0.514` vs. LGBM `0.513`). Exact closed-form linear SHAP runs in `<0.1 ms` with zero heavy ML deps in Docker.*

> **Full benchmarks, EDA, calibration, slice evaluation, ARIMA/SARIMA tables, LSTM v1 vs. v2 plots, bug writeups, and v1 archive:**  
> → **[docs/RESULTS.md](docs/RESULTS.md)**

---

## Highlights

| SHAP Global Feature Drivers | PR Curve (`2026-07-01` Holdout, `n=342`) |
|---|---|
| ![v2 SHAP Summary](data/v2_plots/v2_shap_summary.png) | ![v2 PR Curve](data/v2_plots/v2_pr_curve_2026.png) |

![v2 LSTM Anomaly Timeline](data/v2_plots/v2_lstm_anomaly_timeline.png)

---

## Quickstart

### Run With Docker Compose (Local)

```bash
cp .env.example .env          # add your read-only GITHUB_TOKEN
docker compose up --build
```

Open **`http://localhost:8000/`** (or API docs at **`http://localhost:8000/docs`**).

### API Example

```bash
curl -X POST https://pulsecheck-k9kl.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/pallets/click"}'
```

Returns calibrated `churn_risk`, `status` (`Healthy < 30%`, `Burnout Watch 30–60%`, `Going Ghost > 60%`), `primary_language`, `star_tier`, `top_drivers` (top-3 SHAP clues), and all 24 live GraphQL features.

### Token-Preservation Safeguards

- 30-min bounded TTL cache (`MAX_CACHE_ENTRIES=500`) + 5-min negative cache for `404`s
- Singleflight per-repo locks (concurrent cold hits share **1** GitHub GraphQL call)
- Per-IP limiter (`10` uncached checks/min) + global hourly circuit breaker (`250`/hr)
- GraphQL quota reserve (`200` points left) + stale-cache fallback on `429`/network errors

---

## Reproduce PulseCheck v2

```bash
python -m venv .venv
# activate .venv, then:
pip install -r requirements.txt

python -m src.v2.build_cohort_v2      # unbiased 1,199-repo cohort
python -m src.v2.ingest_v2            # resumable GraphQL ingest -> data/v2/pulsecheck_v2.db
python -m src.v2.build_features_v2    # 24 leak-free features + weekly_metrics_v2
python -m src.v2.eda_baseline_v2      # EDA plots + baselines -> data/v2_plots/
python -m src.v2.train_model_v2       # LogReg vs XGBoost vs LightGBM + calibration + SHAP
python -m src.v2.forecast_backlog_v2  # 20-repo ARIMA/SARIMA vs Persistence
```

Offline LSTM anomaly detection notebooks live in [`notebooks/`](notebooks/) (`02_lstm_autoencoder.ipynb` for v1, `03_lstm_autoencoder_v2.ipynb` for v2). Original v1 scripts remain untouched in `src/` for reproducibility.

---

## License / Portfolio Note

Built end-to-end as a production ML engineering project spanning Data Engineering, Supervised ML, Time Series, Deep Learning, and Deployment. See **[docs/RESULTS.md](docs/RESULTS.md)** for full methodology and known limitations.
