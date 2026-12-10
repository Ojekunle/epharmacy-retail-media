"""Real-time sponsored-products ranking API.

The webshop calls POST /v1/rank when a shopper opens a category page. The
API filters out ineligible products, scores each candidate by expected
incremental sales (predicted uplift x price) and returns the top ads.

Endpoints:
    GET  /health    liveness check + live model version
    POST /v1/rank   rank candidate sponsored products for one page view

Usage:
    uvicorn rmds.api:app --reload
    Then open http://127.0.0.1:8000/docs
"""
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_DIR = Path("models")

# Loaded once at startup, not on every request (loading takes ~100 ms).
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_DIR / "uplift_model.joblib")
    state["card"] = json.loads((MODEL_DIR / "model_card.json").read_text())
    yield


app = FastAPI(title="Sponsored products ranking", lifespan=lifespan)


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

    return RankResponse(
        request_id=req.request_id,
        model_version=state["card"]["model_version"],
        ads=ads,
        excluded=excluded,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )