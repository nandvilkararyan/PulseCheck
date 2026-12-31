"""FastAPI service for PulseCheck repository health predictions and SVG badges."""

from __future__ import annotations

import html
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from src.live_features import (
    GitHubAPIError,
    GitHubRateLimitError,
    InvalidRepoError,
    RepoNotFoundError,
    fetch_live_features,
    parse_repo_identifier,
)

MODEL_PATH = Path("models/churn_model.joblib")
CACHE_TTL_SECONDS = 600  # 10 minutes

# Simple in-memory TTL cache: { "owner/repo": (expires_at_monotonic, payload_dict) }
_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_cache_lock = Lock()


class PredictRequest(BaseModel):
    repo_url: str = Field(
        ...,
        examples=["https://github.com/pallets/click"],
        description="GitHub repository URL or 'owner/repo' slug.",
    )


class PredictResponse(BaseModel):
    repo: str
    churn_risk: float = Field(..., ge=0.0, le=1.0)
    risk_pct: float = Field(..., ge=0.0, le=100.0)
    status: str
    model_name: str
    features: dict[str, float | int]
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


def _render_badge_svg(status: str, risk_pct: float) -> str:
    left_text = "PulseCheck"
    right_text = f"{status} · {round(risk_pct)}%"

    left_w = max(78, len(left_text) * 7 + 16)
    right_w = max(90, int(len(right_text) * 6.8) + 18)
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


def _predict_repo(owner: str, repo: str, artifact: dict[str, Any]) -> PredictResponse:
    cache_key = f"{owner}/{repo}".lower()
    now_mono = time.monotonic()

    with _cache_lock:
        entry = _cache.get(cache_key)
        if entry is not None and entry[0] > now_mono:
            return PredictResponse(**{**entry[1], "cached": True})

    try:
        live = fetch_live_features(owner, repo)
    except RepoNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except GitHubRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except GitHubAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    features = live["features"]
    notes: list[str] = []
    if live["truncated"]:
        notes.append(
            "Repository exceeded pagination cap (10 pages/endpoint); counts reflect most recent items."
        )

    # Short-circuit out-of-distribution repos (model was trained only on commits_90d >= 1)
    if live["commits_90d"] == 0:
        risk = 0.99
        status = "Going Ghost"
        notes.append(
            "0 commits in the last 90 days (already inactive; outside active-repo training domain)."
        )
    else:
        feature_cols: list[str] = artifact["feature_cols"]
        model = artifact["model"]
        X_row = np.array([[float(features[col]) for col in feature_cols]], dtype=float)
        risk = float(model.predict_proba(X_row)[0, 1])
        status = _classify_status(risk)

    payload: dict[str, Any] = {
        "repo": live["full_name"],
        "churn_risk": round(risk, 4),
        "risk_pct": round(risk * 100.0, 1),
        "status": status,
        "model_name": artifact["model_name"],
        "features": features,
        "note": " ".join(notes) if notes else None,
        "cached": False,
        "checked_at": live["checked_at"],
    }

    canonical_key = live["full_name"].lower()
    expires_at = time.monotonic() + CACHE_TTL_SECONDS
    with _cache_lock:
        _cache[cache_key] = (expires_at, payload)
        _cache[canonical_key] = (expires_at, payload)

    return PredictResponse(**payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. Run src/train_model.py first."
        )
    app.state.artifact = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="PulseCheck API",
    description="Predicts whether an active GitHub repository is likely to go quiet in the next 90 days.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    artifact = app.state.artifact
    return {"status": "ok", "model": artifact["model_name"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        owner, repo = parse_repo_identifier(req.repo_url)
    except InvalidRepoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _predict_repo(owner, repo, app.state.artifact)


@app.get("/badge/{owner}/{repo}.svg")
def badge(owner: str, repo: str) -> Response:
    try:
        clean_owner, clean_repo = parse_repo_identifier(f"{owner}/{repo}")
    except InvalidRepoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred = _predict_repo(clean_owner, clean_repo, app.state.artifact)
    svg = _render_badge_svg(pred.status, pred.risk_pct)
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Cache-Control": f"public, max-age={CACHE_TTL_SECONDS}"},
    )
