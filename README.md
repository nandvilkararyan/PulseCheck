# PulseCheck

**A health check-up for GitHub repositories.** Paste a repository URL and PulseCheck analyzes recent commit, contributor, issue, and PR activity to estimate the risk that an active project goes quiet (0 commits) over the next 90 days — served via FastAPI with an embeddable SVG README badge.

```markdown
![PulseCheck](http://localhost:8000/badge/pallets/click.svg)
```

---

## Architecture

```mermaid
flowchart LR
    A["GitHub REST API"] --> B["PostgreSQL (repos, commits, issues)"]
    B --> C["weekly_metrics & cutoff_features"]
    C --> D["LogReg vs XGBoost (90d quiet risk)"]
    C --> E["ARIMA / SARIMA (12w backlog forecast)"]
    C --> F["LSTM Autoencoder (anomaly detection)"]
    D --> G["FastAPI (/predict & /badge/*.svg)"]
    A --> G
    G --> H["Docker Compose"]
```

## Dataset Summary

- **201 repositories** (200 stratified across `lively` = 80, `mid_window` = 60, `older_quiet` = 60 + 1 smoke-test repo)
- **100,405 commits** (`2024-06-01` → `2026-12-26`)
- **53,058 issues & PRs** (`17,951` real issues, `35,107` PRs — separated via `is_pr`)
- **26,934 weekly rows** in `weekly_metrics` (exact `134` contiguous Monday-aligned weeks per repo, zero-filled)
- **290 eligible cutoff rows** (`commits_90d >= 1`):

| Cutoff Date | Eligible Repos | Went Quiet (`y=1`) | Quiet Rate | Split |
|---|---:|---:|---:|---|
| `2025-01-01` | 109 | 33 | 30.3% | Train |
| `2025-07-01` | 95 | 17 | 17.9% | Train |
| `2026-07-01` | 86 | 10 | 11.6% | Holdout |

All backlog counts at historical cutoff `T` use the leakage-free time-travel rule: `created_at <= T AND (closed_at IS NULL OR closed_at > T)`.

---

## Key EDA Findings

Only the two highest-signal exploratory plots are included below — each drives a direct modeling decision:

| Feature Separation (`active` vs. `quiet`) | Multicollinearity Heatmap |
|---|---|
| ![Key Feature Boxplots](data/eda_plots/boxplots_key_features.png) | ![Feature Correlation Matrix](data/eda_plots/correlation_matrix.png) |

- **Strongest clues:** `days_since_last_commit` (median `5.2d` active vs. `41.0d` quiet) and `commits_90d` (`22.5` vs. `2.5`) cleanly separate classes. Counter-intuitively, active repos hold *more* open issues (median `5.0` vs. `2.0`), showing raw backlog size mostly proxies repo popularity rather than abandonment.
- **Collinearity check:** Windowed commit/contributor counts correlate tightly (`contributors_90d ↔ 180d`: `r = 0.98`, `issues_opened ↔ closed`: `r = 0.97`, `commits_90d ↔ 180d`: `r = 0.92`), explaining why Logistic Regression needed scaling + L2 regularization (and why correlated coefficients can flip sign).

---

## Results

### 1. Quiet-Repo Prediction (90-Day Churn Risk)

Evaluated with 5-fold `StratifiedGroupKFold` grouped by `repo_id` on 2025 rows (`n=204`, `50` quiet) and a future-time holdout on `2026-07-01` (`n=86`, `10` quiet).

| Model | CV Train PR-AUC | CV Val PR-AUC | CV OOF PR-AUC | `2026-07-01` PR-AUC |
|---|---:|---:|---:|---:|
| Random baseline | — | — | `0.245` | `0.116` |
| 1-feature `-commits_90d` | — | — | `0.461` | `0.276` |
| 1-feature `days_since_last_commit` | — | — | `0.491` | `0.477` |
| **LogisticRegression (balanced, shipped)** | `0.590` | `0.559 ± 0.073` | **`0.508`** | **`0.556`** |
| XGBoost (`scale_pos_weight=3.08`) | `0.786` | `0.579 ± 0.106` | `0.495` | `0.492` |

- Hard rule baseline (`commits_90d < 5`) on `2026-07-01`: Precision `0.33`, Recall `0.50`, F1 `0.40` (dummy always-0 accuracy is `0.884`, catching `0/10` quiet repos).
- **Why Logistic Regression won:** On 204 training rows, XGBoost showed a wider train–val gap (`0.207` vs. `0.031`). Logistic Regression generalized better to both unseen repos (OOF) and the 2026 holdout.
- **Badge thresholds on `2026-07-01` (LogReg):**
  - `Healthy`: `< 30%` (at `>= 0.30`: Recall `0.900`, Precision `0.237`)
  - `Burnout Watch`: `30% – 60%`
  - `Going Ghost`: `> 60%` (at `>= 0.60`: Recall `0.700`, Precision `0.368`)

![Precision-Recall Curve](data/eda_plots/pr_curve_2026.png)

### 2. Backlog Forecasting (ARIMA / SARIMA vs. Persistence)

Chronological 12-week holdout; `(p, d, q)` selected by train-set AIC (`d` chosen from ADF test).

| Repo | ADF raw `p` | ADF diff-1 `p` | ARIMA Order | Persistence MAE | ARIMA MAE | SARIMA `(1,0,1,13)` MAE |
|---|---:|---:|---|---:|---:|---:|
| `acl-org/acl-anthology` | `1.0000` | `0.0000` | `(2, 1, 2)` | **192.75** | 215.37 | 195.40 |
| `springfall2008/batpred` | `1.0000` | `1.0000` | `(2, 1, 2)` | **31.67** | 93.44 | — |
| `PolicyEngine/policyengine-us` | `1.0000` | `1.0000` | `(0, 1, 0)` | **241.58** | 241.58 | — |
| `cortex-lab/phy` | `0.8743` | `0.0000` | `(0, 1, 0)` | **1.92** | 1.92 | — |
| `ComparativeGenomicsToolkit/cactus` | `0.0823` | `0.0003` | `(2, 1, 2)` | **1.75** | 4.55 | — |

**Key takeaway:** Persistence ("stays the same as today") matched or beat ARIMA on all 5 repos — issue backlogs behave nearly like a random walk with abrupt, unscheduled bursts. On `acl-org/acl-anthology`, seasonal `SARIMA(1,0,1,13)` cut error from `215.37` down to `195.40`.

![ARIMA and SARIMA Forecast](data/eda_plots/arima_forecast_acl-org__acl-anthology.png)

### 3. Anomaly Detection (LSTM Autoencoder vs. Z-Score)

Trained in [notebooks/02_lstm_autoencoder.ipynb](notebooks/02_lstm_autoencoder.ipynb) on 8-week × 7-feature sliding windows (`log1p` + `StandardScaler` fit on train only) split by repo (`159` train repos / `20,193` windows, `40` val repos / `5,080` windows).

- **Convergence:** Train MSE `0.4607 → 0.1137` | Val MSE `0.5229 → 0.1863` (best at epoch 39)
- **95th-percentile thresholds:** LSTM MSE `0.7948` | Z-score `4.5013`
- **Top-5% overlap (`254` flagged):** `116` windows (`45.7%`) agreed with simple Z-score
- **Top LSTM anomalies:** `acl-org/acl-anthology` (`159` issues opened in 1 week; backlog `525`), `AUTO-MAS-Project/AUTO-MAS` (`0` commits, `108` PRs opened)
- **Caught by LSTM, missed by Z-score:** `fairscope/PlanktoScope` (stalled backlog of `141` with `0–4` commits/wk and max `|z| = 2.45–3.48`)

| Loss Curve | Anomaly Timeline |
|---|---|
| ![LSTM Loss Curve](data/eda_plots/lstm_loss_curve.png) | ![LSTM Anomaly Timeline](data/eda_plots/lstm_anomaly_timeline.png) |

---

## Quickstart (Docker Compose)

1. Copy `.env.example` to `.env` and add your read-only GitHub token (and local Postgres password):
   ```bash
   cp .env.example .env
   ```
2. Start PostgreSQL and the FastAPI service:
   ```bash
   docker compose up --build
   ```
3. Open the **PulseCheck web UI** at `http://localhost:8000/` (or Swagger docs at `http://localhost:8000/docs`), or test from the terminal:
   ```bash
   curl http://localhost:8000/health

   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"repo_url": "https://github.com/pallets/click"}'

   curl http://localhost:8000/badge/pallets/click.svg
   ```

### Deploy as a Public Website (Stateless Container)

The live web UI (`GET /`), `/predict`, and `/badge/{owner}/{repo}.svg` talk directly to the GitHub API and `models/churn_model.joblib` — **PostgreSQL is not required in production.**

Deploy straight from this repository's `Dockerfile` on **Render** (Web Service) or **Hugging Face Spaces** (Docker SDK):
1. Connect this GitHub repo.
2. Add environment variable **`GITHUB_TOKEN`** in the host's secrets dashboard (public-repo read-only).
3. On Hugging Face Spaces, set `PORT=7860` (Render injects `PORT` automatically).

**Built-in GitHub token safeguards:**
- 30-min bounded TTL cache (`CACHE_TTL_SECONDS=1800`, `MAX_CACHE_ENTRIES=500`) + 5-min negative cache for `404`s
- Singleflight per-repo locks (concurrent cold requests share **1** GitHub API fetch)
- Per-IP rate limit (`IP_RATE_LIMIT_PER_MIN=10` uncached checks/min) + global hourly circuit breaker (`GLOBAL_LIVE_CHECKS_PER_HOUR=150`)
- Live pagination cap (`GITHUB_MAX_PAGES=6`) + GitHub quota safety reserve (`GITHUB_RATE_LIMIT_RESERVE=200`) + stale-cache fallback on `429`/network errors

Example `/predict` response:

```json
{
  "repo": "pallets/click",
  "churn_risk": 0.0014,
  "risk_pct": 0.1,
  "status": "Healthy",
  "model_name": "LogisticRegression",
  "features": {
    "commits_30d": 27,
    "commits_90d": 82,
    "commits_180d": 193,
    "contributors_30d": 2,
    "contributors_90d": 3,
    "contributors_180d": 6,
    "days_since_last_commit": 5.2148,
    "open_issues_at_cutoff": 78,
    "open_prs_at_cutoff": 8,
    "issues_opened_90d": 26,
    "issues_closed_90d": 21,
    "issue_close_ratio_90d": 0.4468,
    "commit_trend_ratio": 0.9878
  },
  "note": "Repository exceeded pagination cap (10 pages/endpoint); counts reflect most recent items.",
  "cached": false,
  "checked_at": "2026-12-31T13:55:04.625599+00:00"
}
```

### Reproducing the Pipeline Locally

```bash
python -m venv .venv
# activate .venv, then:
pip install -r requirements.txt

python src/check_setup.py       # verify GitHub token (limit=5000) & Postgres
python src/build_repo_list.py   # stratified ~200-repo sample
python src/ingest.py            # idempotent API -> Postgres ingestion
python src/build_features.py    # weekly_metrics + cutoff_features
python src/eda_baseline.py      # EDA plots + baselines
python src/train_model.py       # LogReg vs XGBoost -> models/churn_model.joblib
python src/forecast_backlog.py  # ARIMA/SARIMA 12-week forecast + CSV export
uvicorn src.api:app --reload    # local API without Docker
```

---

## Limitations & Lessons Learned

- **Base-rate / sampling shift:** Stratified sampling intentionally over-represents quiet repos so the model has enough positive examples. Combined with `class_weight="balanced"`, raw probabilities are shifted upward relative to the wild GitHub abandonment rate (strong ranking, conservative warnings).
- **Small holdout positive count:** `2026-07-01` has `10` quiet repos total (`2` on unseen-only repos), so holdout PR-AUC has noticeable variance; model selection relied on 5-fold group CV over 2025 data.
- **Multicollinearity:** Windowed commit/contributor counts correlate strongly (`r = 0.83–0.98`), causing coefficient sign flips in Logistic Regression (`commits_90d = +0.164` alongside `commits_30d = -1.602`).
- **Live API guardrails:** Serving caps pagination at `10` pages per endpoint (fast responses, truncated counts on mega-repos) and short-circuits repos with `commits_90d == 0` as out-of-distribution (`Going Ghost`).
- **In-memory cache:** The 10-minute TTL cache lives in process memory and resets on container restart; production deployment would move it to Redis or PostgreSQL.
- **LSTM not yet in live API:** Anomaly detection runs offline via Colab notebook (`notebooks/02_lstm_autoencoder.ipynb`); live `/predict` focuses on the tabular churn risk model and SVG badge.
