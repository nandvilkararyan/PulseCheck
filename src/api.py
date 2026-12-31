"""FastAPI service for PulseCheck v2 web UI, calibrated GraphQL predictions, SHAP drivers, and SVG badges."""

from __future__ import annotations

import html
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.live_features import InvalidRepoError, parse_repo_identifier
from src.v2.graphql_client import get_graphql_rate_state
from src.v2.live_features_v2 import (
    GraphQLAPIError,
    GraphQLRateLimitError,
    GraphQLRepoNotFoundError,
    apply_calibrator,
    compute_top_drivers,
    fetch_live_features_v2,
)

MODEL_V2_PATH = Path("models/churn_model_v2.joblib")
INDEX_HTML_PATH = Path(__file__).parent / "static" / "index.html"

# Token-preservation settings (configurable via environment variables)
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "1800"))  # 30 minutes
NEGATIVE_CACHE_TTL_SECONDS = int(os.getenv("NEGATIVE_CACHE_TTL_SECONDS", "300"))  # 5 min for 404s
MAX_CACHE_ENTRIES = int(os.getenv("MAX_CACHE_ENTRIES", "500"))
IP_RATE_LIMIT_PER_MIN = int(os.getenv("IP_RATE_LIMIT_PER_MIN", "10"))
GLOBAL_LIVE_CHECKS_PER_HOUR = int(os.getenv("GLOBAL_LIVE_CHECKS_PER_HOUR", "250"))

_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_not_found_cache: dict[str, float] = {}
_cache_lock = Lock()

_inflight_locks: dict[str, Lock] = {}
_inflight_guard = Lock()

_ip_hits: dict[str, deque[float]] = {}
_global_hits: deque[float] = deque()
_limiter_lock = Lock()


class PredictRequest(BaseModel):
    repo_url: str = Field(
        ...,
        examples=["https://github.com/pallets/click"],
        description="GitHub repository URL or 'owner/repo' slug.",
    )


class DriverItem(BaseModel):
    feature: str
    label: str
    value: str
    direction: str
    contribution: float
    strength: float


class PredictResponse(BaseModel):
    repo: str
    churn_risk: float = Field(..., ge=0.0, le=1.0)
    risk_pct: float = Field(..., ge=0.0, le=100.0)
    status: str
    model_name: str
    model_version: str = "2.0"
    primary_language: str = "Unknown"
    star_tier: str = "unknown"
    stars: int = 0
    open_issues_total: int = 0
    open_prs_total: int = 0
    top_drivers: list[DriverItem] = Field(default_factory=list)
    features: dict[str, float | int | None]
    note: str | None = None
    cached: bool = False
    checked_at: str


def _classify_status(risk: float) -> str:
    if risk < 0.30:
        return "Healthy"
    if risk <= 0.60:
        return "Burnout Watch"
    return "Going Ghost"


def _status_color(status: str) -> str:
    if status == "Healthy":
        return "#2da44e"
    if status == "Burnout Watch":
        return "#d29922"
    return "#cf222e"


def _format_pct_label(risk_pct: float) -> str:
    if 0.0 < risk_pct < 1.0:
        return "<1%"
    return f"{round(risk_pct)}%"


def _render_badge_svg(status: str, risk_pct: float) -> str:
    left_text = "PulseCheck"
    right_text = f"{status} · {_format_pct_label(risk_pct)}"

    left_w = max(78, len(left_text) * 7 + 16)
    right_w = max(92, int(len(right_text) * 6.8) + 18)
    total_w = left_w + right_w
    color = _status_color(status)

    safe_left = html.escape(left_text)
    safe_right = html.escape(right_text)
    aria = html.escape(f"{left_text}: {right_text}")

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
        f'role="img" aria-label="{aria}">'
        f"<title>{aria}</title>"
        f'<linearGradient id="s" x2="0" y2="100%">'
        f'<stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
        f'<stop offset="1" stop-opacity=".1"/></linearGradient>'
        f'<clipPath id="r"><rect width="{total_w}" height="20" rx="3" fill="#fff"/></clipPath>'
        f'<g clip-path="url(#r)">'
        f'<rect width="{left_w}" height="20" fill="#555"/>'
        f'<rect x="{left_w}" width="{right_w}" height="20" fill="{color}"/>'
        f'<rect width="{total_w}" height="20" fill="url(#s)"/></g>'
        f'<g fill="#fff" text-anchor="middle" '
        f'font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'text-rendering="geometricPrecision" font-size="110">'
        f'<text x="{left_w * 5}" y="140" transform="scale(.1)" '
        f'fill="#fff">{safe_left}</text>'
        f'<text x="{(left_w + right_w / 2) * 10}" y="140" transform="scale(.1)" '
        f'fill="#fff">{safe_right}</text>'
        f"</g></svg>"
    )


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _get_repo_lock(cache_key: str) -> Lock:
    with _inflight_guard:
        lock = _inflight_locks.get(cache_key)
        if lock is None:
            if len(_inflight_locks) > MAX_CACHE_ENTRIES * 2:
                stale_keys = [k for k, lk in _inflight_locks.items() if not lk.locked()]
                for k in stale_keys[:MAX_CACHE_ENTRIES]:
                    _inflight_locks.pop(k, None)
            lock = Lock()
            _inflight_locks[cache_key] = lock
        return lock


def _prune_cache_unlocked(now_mono: float) -> None:
    expired = [k for k, (exp, _) in _cache.items() if exp <= now_mono]
    for k in expired:
        _cache.pop(k, None)

    while len(_cache) >= MAX_CACHE_ENTRIES:
        oldest_key = min(_cache.items(), key=lambda item: item[1][0])[0]
        _cache.pop(oldest_key, None)

    expired_nf = [k for k, exp in _not_found_cache.items() if exp <= now_mono]
    for k in expired_nf:
        _not_found_cache.pop(k, None)


def _check_and_record_live_quota(ip: str) -> None:
    now = time.monotonic()
    minute_ago = now - 60.0
    hour_ago = now - 3600.0

    with _limiter_lock:
        while _global_hits and _global_hits[0] <= hour_ago:
            _global_hits.popleft()
        if len(_global_hits) >= GLOBAL_LIVE_CHECKS_PER_HOUR:
            retry_after = max(1, int(3600.0 - (now - _global_hits[0])))
            raise HTTPException(
                status_code=429,
                detail="Hourly live check limit reached to protect the shared GitHub API quota. Cached repos still work — try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )

        if len(_ip_hits) > 2000:
            stale_ips = [k for k, q in _ip_hits.items() if not q or q[-1] <= minute_ago]
            for k in stale_ips:
                _ip_hits.pop(k, None)

        dq = _ip_hits.setdefault(ip, deque())
        while dq and dq[0] <= minute_ago:
            dq.popleft()
        if len(dq) >= IP_RATE_LIMIT_PER_MIN:
            retry_after = max(1, int(60.0 - (now - dq[0])))
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({IP_RATE_LIMIT_PER_MIN} new repo checks/min). Wait {retry_after}s and retry.",
                headers={"Retry-After": str(retry_after)},
            )

        dq.append(now)
        _global_hits.append(now)


def _predict_repo(
    owner: str, repo: str, artifact: dict[str, Any], client_ip: str
) -> PredictResponse:
    cache_key = f"{owner}/{repo}".lower()
    now_mono = time.monotonic()

    stale_payload: dict[str, Any] | None = None
    with _cache_lock:
        entry = _cache.get(cache_key)
        if entry is not None:
            if entry[0] > now_mono:
                return PredictResponse(**{**entry[1], "cached": True})
            stale_payload = entry[1]
        nf_exp = _not_found_cache.get(cache_key)
        if nf_exp is not None and nf_exp > now_mono:
            raise HTTPException(
                status_code=404,
                detail="Repository not found or is private on GitHub (cached).",
            )

    repo_lock = _get_repo_lock(cache_key)
    with repo_lock:
        now_mono = time.monotonic()
        with _cache_lock:
            entry = _cache.get(cache_key)
            if entry is not None and entry[0] > now_mono:
                return PredictResponse(**{**entry[1], "cached": True})
            nf_exp = _not_found_cache.get(cache_key)
            if nf_exp is not None and nf_exp > now_mono:
                raise HTTPException(
                    status_code=404,
                    detail="Repository not found or is private on GitHub (cached).",
                )

        try:
            _check_and_record_live_quota(client_ip)
            live = fetch_live_features_v2(owner, repo)
        except GraphQLRepoNotFoundError as exc:
            with _cache_lock:
                _prune_cache_unlocked(time.monotonic())
                _not_found_cache[cache_key] = time.monotonic() + NEGATIVE_CACHE_TTL_SECONDS
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (GraphQLRateLimitError, HTTPException) as exc:
            if stale_payload is not None:
                fallback_note = (stale_payload.get("note") or "").strip()
                suffix = "Serving last cached result while GitHub rate limit recovers."
                note = f"{fallback_note} {suffix}".strip()
                return PredictResponse(**{**stale_payload, "cached": True, "note": note})
            if isinstance(exc, HTTPException):
                raise
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GraphQLAPIError as exc:
            if stale_payload is not None:
                fallback_note = (stale_payload.get("note") or "").strip()
                suffix = "Serving last cached result because GitHub API was unreachable."
                note = f"{fallback_note} {suffix}".strip()
                return PredictResponse(**{**stale_payload, "cached": True, "note": note})
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        features = live["features"]
        notes: list[str] = []

        if live["commits_90d"] == 0:
            risk = 0.99
            status = "Going Ghost"
            top_drivers = [
                {
                    "feature": "commits_90d",
                    "label": "Commits (90d)",
                    "value": "0",
                    "direction": "increases_risk",
                    "contribution": 1.0,
                    "strength": 1.0,
                }
            ]
            notes.append(
                "0 commits in the last 90 days (already inactive; outside active-repo training domain)."
            )
        else:
            feature_cols: list[str] = artifact["feature_cols"]
            model = artifact["model"]
            x_row = np.array(
                [[np.nan if features.get(c) is None else float(features[c]) for c in feature_cols]],
                dtype=float,
            )
            raw_prob = float(model.predict_proba(x_row)[0, 1])
            risk = apply_calibrator(artifact, raw_prob)
            status = _classify_status(risk)
            top_drivers = compute_top_drivers(artifact, features, top_k=3)

            if live["human_commits_90d"] == 0:
                notes.append(
                    "All recent commits in the last 90 days are from automated bots — 0 human commits detected."
                )

        if not live["history_complete"]:
            notes.append(
                "High-velocity repo: commit history capped to recent GraphQL pages; server-side totalCount still used."
            )

        payload: dict[str, Any] = {
            "repo": live["full_name"],
            "churn_risk": round(risk, 4),
            "risk_pct": round(risk * 100.0, 1),
            "status": status,
            "model_name": artifact["model_name"],
            "model_version": str(artifact.get("version", "2.0")),
            "primary_language": live["primary_language"],
            "star_tier": live["star_tier"],
            "stars": live["stars"],
            "open_issues_total": live["open_issues_total"],
            "open_prs_total": live["open_prs_total"],
            "top_drivers": top_drivers,
            "features": features,
            "note": " ".join(notes) if notes else None,
            "cached": False,
            "checked_at": live["checked_at"],
        }

        canonical_key = live["full_name"].lower()
        expires_at = time.monotonic() + CACHE_TTL_SECONDS
        with _cache_lock:
            _prune_cache_unlocked(time.monotonic())
            _cache[cache_key] = (expires_at, payload)
            _cache[canonical_key] = (expires_at, payload)

        return PredictResponse(**payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_V2_PATH.exists():
        raise RuntimeError(
            f"v2 model artifact not found at {MODEL_V2_PATH}. Run python -m src.v2.train_model_v2 first."
        )
    app.state.artifact = joblib.load(MODEL_V2_PATH)
    yield


app = FastAPI(
    title="PulseCheck API",
    description="Predicts whether an active GitHub repository is likely to go quiet (0 human commits & PR merges) in the next 90 days.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(INDEX_HTML_PATH, media_type="text/html")


@app.get("/health")
def health() -> dict[str, Any]:
    artifact = app.state.artifact
    rate = get_graphql_rate_state()
    with _cache_lock:
        cache_size = len(_cache)
    return {
        "status": "ok",
        "version": str(artifact.get("version", "2.0")),
        "model": artifact["model_name"],
        "train_rows": artifact.get("train_rows"),
        "train_repos": artifact.get("train_repos"),
        "holdout_pr_auc": round(float(artifact.get("holdout_pr_auc", 0.0)), 3),
        "cache_entries": cache_size,
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
        "graphql_rate_remaining": rate["remaining"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    try:
        owner, repo = parse_repo_identifier(req.repo_url)
    except InvalidRepoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _predict_repo(owner, repo, app.state.artifact, _client_ip(request))


@app.get("/badge/{owner}/{repo}.svg")
def badge(owner: str, repo: str, request: Request) -> Response:
    try:
        clean_owner, clean_repo = parse_repo_identifier(f"{owner}/{repo}")
    except InvalidRepoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred = _predict_repo(clean_owner, clean_repo, app.state.artifact, _client_ip(request))
    svg = _render_badge_svg(pred.status, pred.risk_pct)
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={
            "Cache-Control": f"public, max-age={CACHE_TTL_SECONDS}, stale-while-revalidate=3600"
        },
    )
