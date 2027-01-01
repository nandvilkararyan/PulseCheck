# PulseCheck — Full Results, Methodology & v1 vs. v2 Comparison

This document archives every benchmark, EDA finding, model comparison, data-engineering catch, and limitation across **PulseCheck v1** (`201`-repo learning baseline) and **PulseCheck v2** (`1,199`-repo unbiased GraphQL production cohort).

---

## 1. Dataset Funnel (Exact Verified Counts)

PulseCheck v2 removed v1's outcome-filtered `pushed:` search buckets and expanded from `stars: 50–1,000` to all 4 star tiers across 6 languages (`Python`, `JavaScript`, `TypeScript`, `Go`, `Rust`, `Java`).

| Stage | v1 | v2 | Why the count narrows |
|---|---:|---:|---|
| **Ingested into DB** | `201` | **`1,199`** | `300` micro, `300` small, `300` medium, `299` large |
| **Complete 134-week history** | `201` | **`858`** | `341` mega-repos exceeded the 500-commit page cap (excluded from weekly series to avoid fake `0`s in 2024) |
| **Active (`>0` commits, LSTM)** | `199` | **`516`** | `342` repos had `0` commits across all 134 weeks (`166` micro, `113` small, `51` medium, `12` large) — dropped so all-zero lines don't dominate MSE |
| **Eligible for churn ML** | `290` rows (`146` repos) | **`2,333` rows** (`582` repos) | Had `>=1` commit in `(T-90d, T]` + complete 180d lookback window |
| **Train set** | `204` rows (`131` repos) | **`1,991` rows** (`548` repos) | Matches live `/health` → `train_repos: 548` |
| **Holdout (`2026-07-01`)** | `86` rows (`10` quiet, `2` unseen) | **`342` rows** (`76` quiet, `34` unseen / `9` quiet) | Future-time holdout with zero temporal leakage |

Raw v2 volume stored in SQLite (`data/v2/pulsecheck_v2.db`): **`225,522` commits** (`22,079` = **`9.8%`** bots), **`67,121` issues** (with first-response timestamps), **`68,907` PRs** (with `mergedAt`), and **`13,265` releases**.

All historical backlog counts use the leak-free time-travel rule:

```sql
created_at <= T AND (closed_at IS NULL OR closed_at > T)
```

---

## 2. PulseCheck v2: Before vs. After Findings

| Metric | v1 (201 Repos) | v2 (1,199 Repos Ingested) | Impact |
|---|---:|---:|---|
| Natural quiet rate across cutoffs | `30.3% → 17.9% → 11.6%` | **`21.4% – 24.6%`** (all 7 quarters) | Eliminated `pushed:` sampling drift |
| Bot commits detected | None | **`22,079` (`9.8%`)** | **`54` bot-only zombies** caught (`2.31%`) |
| `2026-07-01` PR-AUC (`v1` label) | `0.556` (LogReg) | **`0.632`** (LightGBM) / **`0.628`** (XGB) | **`+0.076`** apples-to-apples |
| `2026-07-01` PR-AUC (`human` label) | `0.471` (`days_since_commit`) | **`0.599`** (LogReg*) / **`0.635`** (XGB) | **`+0.128` to `+0.164`** vs. baseline |
| Precision at `>= 0.30` badge threshold | `0.237` (inflated weights) | **`0.574`** (unweighted + Platt cal.) | **2.4× cleaner warnings** (`76.3%` recall) |
| Precision at `>= 0.60` (`Going Ghost`) | `0.368` | **`0.667`** | **1.8× fewer false alarms** |
| Unseen-only `2026-07-01` PR-AUC | `n=15, pos=2` (noisy) | **`n=34, pos=9` → `0.786`** (all 3 models) | Reliable unseen generalization |
| ARIMA / SARIMA wins vs. Persistence | `0 / 5` (`0%`) | **`8 / 20` (`40%`)** | Gains emerge on active mid/large repos |
| LSTM Val MSE (best epoch) | `0.1863` (gap `0.073`) | **`0.1356`** (gap **`0.003`**) | **−27%** val error, zero overfitting |

*\*Shipped v2 model is calibrated `LogisticRegression` (`4.9 KB`), chosen strictly by 5-fold `StratifiedGroupKFold` OOF PR-AUC (`0.519` vs. XGBoost `0.514` vs. LightGBM `0.513`, lowest train–val gap `0.021`). Zero `xgboost`, `lightgbm`, `shap`, or `pandas` needed in the slim serving image; exact closed-form linear SHAP runs in `<0.1 ms`.*

### v2 EDA Plots

| Unbiased Class Balance (7 Quarters, 4 Tiers, 6 Languages) | Bot-Commit Distortion by Star Tier |
|---|---|
| ![v2 Class Balance](../data/v2_plots/v2_class_balance.png) | ![v2 Bot Distortion](../data/v2_plots/v2_bot_distortion.png) |

| Key Feature Separation | Core Feature Correlation Matrix |
|---|---|
| ![v2 Feature Separation](../data/v2_plots/v2_feature_separation.png) | ![v2 Correlation Matrix](../data/v2_plots/v2_correlation_matrix.png) |

- **Bot filtering alone added `+0.043` PR-AUC:** Switching the 1-feature recency baseline from `days_since_last_commit` → `days_since_last_human_commit` lifted `2026-07-01` PR-AUC from **`0.471 → 0.514`**. On `micro` repos (`10–49★`), **`16.6%`** of commits were automated bots and **`7.1%`** of "active" cutoffs had **zero human commits**.
- **Truncation-leakage bug caught & fixed during EDA:** Initial v2 runs showed *quiet* repos having higher median merged PRs (`1.0` vs. `0.0`) because `recentPRs(first: 100, orderBy: UPDATED_AT DESC)` dropped 2025 PRs on high-velocity repos. Fixed in `src/v2/build_features_v2.py` by masking uncovered historical windows as `NaN` rather than fake `0`s.

### v2 Modeling, Calibration, SHAP & Slice Evaluation

| PR Curve (`2026-07-01` Holdout, `n=342`) | Probability Calibration (Raw vs. Platt) |
|---|---|
| ![v2 PR Curve](../data/v2_plots/v2_pr_curve_2026.png) | ![v2 Calibration](../data/v2_plots/v2_calibration_curve.png) |

| SHAP Global Feature Drivers | Slice Evaluation (Star Tiers & Languages) |
|---|---|
| ![v2 SHAP Summary](../data/v2_plots/v2_shap_summary.png) | ![v2 Slice Performance](../data/v2_plots/v2_slice_performance.png) |

- **Model table (`went_quiet_human`, `2026-07-01` holdout, `n=342`, `pos=76`):**
  - `LogisticRegression` — Train `0.551` | Val `0.530 ± 0.054` | OOF `0.519` | Holdout **`0.599`** | Brier `0.118`
  - `XGBoost` — Train `0.693` | Val `0.528 ± 0.055` | OOF `0.514` | Holdout **`0.635`** | Brier **`0.112`**
  - `LightGBM` — Train `0.737` | Val `0.531 ± 0.052` | OOF `0.513` | Holdout **`0.618`** | Brier **`0.112`**
- **Star-tier consistency:** `micro` **`0.633`**, `small` **`0.611`**, `medium` **`0.577`**, `large` **`0.596`** (Brier **`0.084`**).
- **Language variance:** `JavaScript` **`0.848`**, `Java` **`0.739`**, `Rust` **`0.698`**, `TypeScript` **`0.611`**, `Python` **`0.552`**, `Go` **`0.470`**.

---

## 3. v2 Time Series Forecasting (20 Diverse Repos)

Chronological 12-week holdout on `backlog_index` across up to 5 variable-backlog repos per star tier (`src/v2/forecast_backlog_v2.py`).

- **Winner counts:** Persistence **`12`**, ARIMA **`4`**, SARIMA `(1,0,1,13)` **`4`** (`8 / 20` = **`40%`** beaten by ARIMA/SARIMA).
- **Notable wins over Persistence:** `anszom/rethink` (`6.20` vs `17.83`), `redlib-org/redlib` (`4.68` vs `8.75`), `charmbracelet/gum` (`4.23` vs `7.08`), `syhyz1990/baiduyun` (`0.51` vs `2.33`).
- Flat micro repos and abrupt-burst large repos (`nektos/act`, `storytold/artcraft`) still favor Persistence.

![v2 Forecast Comparison](../data/v2_plots/v2_forecast_comparison.png)

---

## 4. v2 LSTM Autoencoder Anomaly Detection (vs. v1)

Trained on Kaggle GPU (`T4`) in [`notebooks/03_lstm_autoencoder_v2.ipynb`](../notebooks/03_lstm_autoencoder_v2.ipynb) using the same architecture as v1 (`SEQ_LEN=8`, `hidden=32`, `bottleneck=16`, `log1p` + train-only `StandardScaler`, 80/20 split by `repo_id`) on bot-aware weekly features (`commits_count`, `human_commits`, `issues_opened`, `issues_closed`, `prs_opened`, `prs_merged`, `backlog_index`).

| Metric | v1 LSTM (`02_lstm_autoencoder.ipynb`) | v2 LSTM (`03_lstm_autoencoder_v2.ipynb`) |
|---|---:|---:|
| Active repos (`>0` commits) | `199` (`159` train / `40` val) | **`516`** (`412` train / `104` val) — **2.6×** |
| 8-week × 7-feature windows | `20,193` train / `5,080` val | **`52,324` train / `13,208` val** — **2.6×** |
| Train MSE → Final | `0.4607 → 0.1137` | `0.5939 → 0.1383` |
| **Val MSE (best epoch)** | `0.1863` (epoch 39) | **`0.1356`** (epoch 40, **−27%**) |
| **Train–Val gap** | `0.073` | **`0.003`** (zero overfitting) |
| 95th-pct LSTM MSE threshold | `0.7948` | **`0.6739`** |
| Top-5% flagged / Z-score overlap | `254` / `116` (`45.7%`) | `661` / `259` (**`39.2%`**) |

| v2 Loss Curve | v2 Anomaly Timeline (`maotoumao/MusicFree`) |
|---|---|
| ![v2 LSTM Loss Curve](../data/v2_plots/v2_lstm_loss_curve.png) | ![v2 LSTM Anomaly Timeline](../data/v2_plots/v2_lstm_anomaly_timeline.png) |

![v2 LSTM Anomaly Rate by Tier and Language](../data/v2_plots/v2_lstm_anomaly_by_tier.png)

- **Key conclusions:**
  - Val MSE tracked Train MSE almost identically (`0.1356` vs. `0.1383`, still falling slightly at epoch 40 — 60–80 epochs could improve it further).
  - On `maotoumao/MusicFree`, ~12 months of near-zero activity ended in a **`140`-human-commit spike** (`MSE = 5.22`, ~8× threshold).
  - Sequence modeling caught multi-week context shifts Z-score completely missed: #2 anomaly `storytold/artcraft` (`MSE = 4.31`, `z = 2.42`) and `supabase-community/postgrest-rs` (`MSE = 3.38`, `z = 1.04`).
  - **Global threshold limitation:** `large` (`8.5%`) and `medium` (`8.1%`) repos were flagged ~6× more often than `micro` (`1.4%`), and `TypeScript` (`8.0%`) / `Python` (`7.5%`) far more than `Java` (`0.9%`), motivating per-tier or per-repo thresholds in a future v3.

---

## 5. PulseCheck v1 Archive (Original 201-Repo Baseline)

### v1 Dataset & Class Balance
- **`201` repos** (stratified: `lively=80`, `mid_window=60`, `older_quiet=60`, plus 1 test repo), **`100,405` commits**, **`53,058` issues/PRs** (`17,951` issues, `35,107` PRs), **`26,934` weekly rows** (`134` weeks/repo).
- Cutoffs: `2025-01-01` (`109`, `33` quiet, `30.3%`), `2025-07-01` (`95`, `17` quiet, `17.9%`), `2026-07-01` (`86`, `10` quiet, `11.6%`).

| Feature Separation (`active` vs. `quiet`) | Multicollinearity Heatmap |
|---|---|
| ![v1 Feature Boxplots](../data/eda_plots/boxplots_key_features.png) | ![v1 Correlation Matrix](../data/eda_plots/correlation_matrix.png) |

### v1 Classification (`2026-07-01` Holdout, `n=86`, `pos=10`)

| Model | CV Train PR-AUC | CV Val PR-AUC | CV OOF PR-AUC | `2026-07-01` PR-AUC |
|---|---:|---:|---:|---:|
| Random baseline | — | — | `0.245` | `0.116` |
| 1-feature `-commits_90d` | — | — | `0.461` | `0.276` |
| 1-feature `days_since_last_commit` | — | — | `0.491` | `0.477` |
| **LogisticRegression (balanced)** | `0.590` | `0.559 ± 0.073` | **`0.508`** | **`0.556`** |
| XGBoost (`scale_pos_weight=3.08`) | `0.786` | `0.579 ± 0.106` | `0.495` | `0.492` |

- Hard rule (`commits_90d < 5`): Precision `0.33`, Recall `0.50`, F1 `0.40` (dummy always-0 accuracy was `0.884`, catching `0/10`).
- Threshold checks (LogReg): `>= 0.30` → Recall `0.900`, Precision `0.237`; `>= 0.60` → Recall `0.700`, Precision `0.368`.

![v1 PR Curve](../data/eda_plots/pr_curve_2026.png)

### v1 ARIMA / SARIMA (5 Top-Variance Repos)

| Repo | ADF raw `p` | ADF diff-1 `p` | Order | Persistence MAE | ARIMA MAE | SARIMA `(1,0,1,13)` MAE |
|---|---:|---:|---|---:|---:|---:|
| `acl-org/acl-anthology` | `1.0000` | `0.0000` | `(2, 1, 2)` | **192.75** | 215.37 | 195.40 |
| `springfall2008/batpred` | `1.0000` | `1.0000` | `(2, 1, 2)` | **31.67** | 93.44 | — |
| `PolicyEngine/policyengine-us` | `1.0000` | `1.0000` | `(0, 1, 0)` | **241.58** | 241.58 | — |
| `cortex-lab/phy` | `0.8743` | `0.0000` | `(0, 1, 0)` | **1.92** | 1.92 | — |
| `ComparativeGenomicsToolkit/cactus` | `0.0823` | `0.0003` | `(2, 1, 2)` | **1.75** | 4.55 | — |

![v1 ARIMA Forecast](../data/eda_plots/arima_forecast_acl-org__acl-anthology.png)

### v1 LSTM Autoencoder (`notebooks/02_lstm_autoencoder.ipynb`)

| Loss Curve | Anomaly Timeline |
|---|---|
| ![v1 LSTM Loss Curve](../data/eda_plots/lstm_loss_curve.png) | ![v1 LSTM Anomaly Timeline](../data/eda_plots/lstm_anomaly_timeline.png) |

---

## 6. Known Limitations & Future v3 Ideas

- **Dataset scale ceiling of per-repo GraphQL:** `1,199` repos took ~24 min via GraphQL (`5,000 pts/hr`). Scaling to `10,000–50,000+` repos cleanly requires **GH Archive on BigQuery**.
- **Mega-repo commit cap:** `341` high-velocity repos hit the 500-commit cap in offline v2 ingestion; live serving uses GraphQL `totalCount` fallback and flags truncated repos transparently.
- **Language gap:** Go (`0.470` PR-AUC) lags JavaScript (`0.848`) and Java (`0.739`) — language-specific baselines or interaction features in LightGBM/XGBoost could close this gap.
- **Global LSTM anomaly threshold:** Over-flags `large`/`medium` repos relative to `micro`; per-tier or per-repo thresholds would normalize alert volume.
- **In-memory cache:** 30-min TTL cache + rate limiters live in process memory (resets on container restart). Production multi-instance scale would move caching/quotas to Redis or PostgreSQL.
- **Offline modules:** ARIMA/SARIMA and the LSTM autoencoder are offline analysis modules and are not invoked by the live Render API.
