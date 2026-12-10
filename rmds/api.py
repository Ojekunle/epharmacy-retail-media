"""Real-time sponsored-products ranking API.

The webshop calls POST /v1/rank when a shopper opens a category page. The
API filters out ineligible products, scores each candidate by expected
incremental sales (predicted uplift x price) and returns the top ads.

Endpoints:
    GET  /health    liveness check + live model version
    GET  /metrics   request counts, error counts, latency percentiles
    GET  /drift     PSI of recent traffic vs. the training data, per feature
    POST /v1/rank   rank candidate sponsored products for one page view

Every ranking decision is written as one structured JSON log line, so any
single request can be traced later ("why didn't campaign C2 show?").

Usage:
    uvicorn rmds.api:app --reload
    Then open http://127.0.0.1:8000/docs
"""
import json
import logging
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from rmds.drift import psi, status

MODEL_DIR = Path("models")
LATENCY_WINDOW = 10_000   # latency percentiles over the last N rank requests
DRIFT_WINDOW = 3_000      # drift is computed over the last N scored rows
DRIFT_MIN_ROWS = 500      # fewer rows than this: too noisy to judge

# --- Logging -----------------------------------------------------------------
# One JSON object per line: easy for log tools to search and filter.
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rmds.api")


def log_event(event, **fields):
    """Write one structured log line with a UTC timestamp."""
    record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    logger.info(json.dumps(record))


# Loaded once at startup, not on every request (loading takes ~100 ms).
state = {}

# In-memory metrics. In production these would be exported to a monitoring
# system (e.g. Prometheus + Grafana, or Azure Monitor) and kept across restarts.
metrics = {
    "started_at": time.time(),
    "requests_by_status": Counter(),   # e.g. {"200": 950, "422": 12, "500": 1}
    "rank_latency_ms": deque(maxlen=LATENCY_WINDOW),
    # Recent model inputs (feature values only, no personal data).
    "recent_features": deque(maxlen=DRIFT_WINDOW),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_DIR / "uplift_model.joblib")
    state["card"] = json.loads((MODEL_DIR / "model_card.json").read_text())
    log_event("startup", model_version=state["card"]["model_version"])
    yield


app = FastAPI(title="Sponsored products ranking", lifespan=lifespan)


# --- Middleware: runs around every request -----------------------------------

@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Count every request by status code and time the ranking endpoint."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        metrics["requests_by_status"]["500"] += 1   # our bug, not the caller's
        log_event("server_error", path=request.url.path, error=repr(exc))
        raise
    metrics["requests_by_status"][str(response.status_code)] += 1
    if request.url.path == "/v1/rank" and response.status_code == 200:
        metrics["rank_latency_ms"].append((time.perf_counter() - start) * 1000)
    return response


# --- Request and response schemas --------------------------------------------
# Pydantic validates every request: wrong types or missing fields get a clear
# 422 error instead of crashing the model.

class Shopper(BaseModel):
    tenure_days: int = Field(ge=0)
    orders_90d: int = Field(ge=0)
    app_user: int = Field(ge=0, le=1)
    preferred_category: str


class Candidate(BaseModel):
    campaign_id: str
    brand: str
    category: str
    price_eur: float = Field(gt=0)
    bid_eur: float = Field(gt=0)
    is_rx: bool = False
    prior_brand_purchases: int = Field(0, ge=0)


class RankRequest(BaseModel):
    request_id: str
    shopper: Shopper
    candidates: list[Candidate] = Field(min_length=1, max_length=100)
    slots: int = Field(3, ge=1, le=10)


class RankedAd(BaseModel):
    slot: int
    campaign_id: str
    brand: str
    predicted_uplift: float
    expected_incremental_sales_eur: float


class RankResponse(BaseModel):
    request_id: str
    model_version: str
    ads: list[RankedAd]
    excluded: list[str]
    latency_ms: float


# --- Endpoints ---------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["card"]["model_version"]}


@app.get("/metrics")
def get_metrics():
    """Service health at a glance: traffic, errors and latency."""
    by_status = metrics["requests_by_status"]
    total = sum(by_status.values())
    server_errors = sum(n for code, n in by_status.items() if code.startswith("5"))
    client_errors = sum(n for code, n in by_status.items() if code.startswith("4"))

    latencies = np.array(metrics["rank_latency_ms"])
    if len(latencies):
        latency = {f"p{q}": round(float(np.percentile(latencies, q)), 2)
                   for q in (50, 95, 99)}
    else:
        latency = {"p50": None, "p95": None, "p99": None}

    return {
        "model_version": state["card"]["model_version"],
        "uptime_seconds": round(time.time() - metrics["started_at"]),
        "requests_total": total,
        "requests_by_status": dict(by_status),
        "client_error_rate": round(client_errors / total, 4) if total else 0.0,
        "server_error_rate": round(server_errors / total, 4) if total else 0.0,
        "rank_latency_ms": latency,
        "latency_sample_size": len(latencies),
    }


@app.get("/drift")
def get_drift():
    """Compare recent live traffic with the training data, feature by feature.

    Status per feature from PSI: ok (< 0.1), watch (0.1-0.25), alert (> 0.25).
    The overall status is the worst feature status.
    """
    rows = len(metrics["recent_features"])
    if rows < DRIFT_MIN_ROWS:
        return {"status": "insufficient_data", "rows": rows, "min_rows": DRIFT_MIN_ROWS}

    live = np.array(metrics["recent_features"])
    profile = state["card"]["reference_profile"]
    features = state["card"]["features"]

    report = {}
    for j, f in enumerate(features):
        score = psi(profile[f], live[:, j])
        report[f] = {"psi": round(score, 3), "status": status(score)}

    order = ["ok", "watch", "alert"]
    overall = max((r["status"] for r in report.values()), key=order.index)
    drifted = [f for f, r in report.items() if r["status"] != "ok"]

    if overall == "alert":
        log_event("drift_alert", model_version=state["card"]["model_version"],
                  drifted=drifted, rows=rows)

    return {"status": overall, "rows": rows, "drifted_features": drifted,
            "features": report}


@app.post("/v1/rank", response_model=RankResponse)
def rank(req: RankRequest):
    start = time.perf_counter()

    # 1. Compliance: prescription medicines can't be advertised to consumers.
    eligible = [c for c in req.candidates if not c.is_rx]
    excluded = [c.campaign_id for c in req.candidates if c.is_rx]

    ads = []
    if eligible:
        # 2. Build one feature row per candidate, in the same order and with
        #    the same names as in training (avoids training/serving skew).
        s = req.shopper
        X = pd.DataFrame({
            "tenure_days": [s.tenure_days] * len(eligible),
            "orders_90d": [s.orders_90d] * len(eligible),
            "app_user": [s.app_user] * len(eligible),
            "affinity_match": [int(c.category == s.preferred_category) for c in eligible],
            "prior_brand_purchases": [c.prior_brand_purchases for c in eligible],
            "price_eur": [c.price_eur for c in eligible],
        })[state["card"]["features"]]

        # Keep the model inputs for drift monitoring.
        metrics["recent_features"].extend(X.to_numpy(dtype=float))

        # 3. Score: expected extra sales if we show this ad.
        uplift = state["model"].predict_uplift(X).clip(min=0)
        expected_sales = uplift * X["price_eur"].to_numpy()

        # 4. Rank and fill the slots.
        order = expected_sales.argsort()[::-1][: req.slots]
        for slot, i in enumerate(order, start=1):
            ads.append(RankedAd(
                slot=slot,
                campaign_id=eligible[i].campaign_id,
                brand=eligible[i].brand,
                predicted_uplift=round(float(uplift[i]), 5),
                expected_incremental_sales_eur=round(float(expected_sales[i]), 4),
            ))

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # 5. One structured log line per decision: enough to explain it later.
    #    No personal data is logged, only the request ID and model outputs.
    log_event(
        "rank",
        request_id=req.request_id,
        model_version=state["card"]["model_version"],
        n_candidates=len(req.candidates),
        shown=[a.campaign_id for a in ads],
        not_shown=[c.campaign_id for c in eligible
                   if c.campaign_id not in {a.campaign_id for a in ads}],
        excluded_rx=excluded,
        latency_ms=latency_ms,
    )

    return RankResponse(
        request_id=req.request_id,
        model_version=state["card"]["model_version"],
        ads=ads,
        excluded=excluded,
        latency_ms=latency_ms,
    )