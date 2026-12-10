"""Tests for the ranking API. Requires a trained model in models/."""
from fastapi.testclient import TestClient

from rmds.api import app

SHOPPER = {"tenure_days": 30, "orders_90d": 1, "app_user": 1,
           "preferred_category": "allergy"}


def candidate(cid, **extra):
    return {"campaign_id": cid, "brand": f"Brand{cid}", "category": "allergy",
            "price_eur": 12.0, "bid_eur": 0.6, **extra}


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_rx_is_never_served():
    body = {"request_id": "t1", "shopper": SHOPPER, "slots": 5,
            "candidates": [candidate("RX", is_rx=True), candidate("OK")]}
    with TestClient(app) as client:
        result = client.post("/v1/rank", json=body).json()

    served = [ad["campaign_id"] for ad in result["ads"]]
    assert served == ["OK"]
    assert result["excluded"] == ["RX"]


def test_slots_are_respected_and_sorted():
    body = {"request_id": "t2", "shopper": SHOPPER, "slots": 2,
            "candidates": [candidate("A"), candidate("B", prior_brand_purchases=3),
                           candidate("C", price_eur=30.0)]}
    with TestClient(app) as client:
        ads = client.post("/v1/rank", json=body).json()["ads"]

    assert len(ads) == 2
    assert ads[0]["expected_incremental_sales_eur"] >= ads[1]["expected_incremental_sales_eur"]


def test_invalid_request_is_rejected():
    body = {"request_id": "t3", "shopper": SHOPPER, "candidates": []}  # no candidates
    with TestClient(app) as client:
        assert client.post("/v1/rank", json=body).status_code == 422


def test_scoring_is_fast():
    body = {"request_id": "t4", "shopper": SHOPPER,
            "candidates": [candidate(str(i)) for i in range(20)]}
    with TestClient(app) as client:
        client.post("/v1/rank", json=body)            # warm-up call
        result = client.post("/v1/rank", json=body).json()

    assert result["latency_ms"] < 50