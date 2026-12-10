"""Send simulated shopper traffic to the ranking API.

Two scenarios:
    normal         shoppers drawn from the same distribution as training
    new_customers  a wave of brand-new customers (e.g. after a TV campaign):
                   tenure < 30 days, no recent orders, never bought the brand

Usage (API must be running):
    python scripts/send_traffic.py normal
    python scripts/send_traffic.py new_customers
"""
import sys

import httpx
import numpy as np
import pandas as pd

API_URL = "http://127.0.0.1:8000"
DATA_PATH = "data/ad_requests.parquet"
N_REQUESTS = 1_000
CANDIDATES_PER_REQUEST = 3
SEED = 7


def make_request(i, rows, scenario, rng):
    """Build one /v1/rank request from sampled training-like rows."""
    shopper_row = rows.iloc[0]
    shopper = {
        "tenure_days": int(shopper_row["tenure_days"]),
        "orders_90d": int(shopper_row["orders_90d"]),
        "app_user": int(shopper_row["app_user"]),
        "preferred_category": "allergy",
    }
    if scenario == "new_customers":
        shopper["tenure_days"] = int(rng.integers(1, 30))
        shopper["orders_90d"] = 0

    candidates = []
    for k, (_, r) in enumerate(rows.iterrows()):
        candidates.append({
            "campaign_id": f"C{k + 1}",
            "brand": f"Brand{k + 1}",
            # Same category as the shopper's favourite -> affinity_match = 1
            "category": "allergy" if r["affinity_match"] == 1 else "vitamins",
            "price_eur": float(r["price_eur"]),
            "bid_eur": float(r["bid_eur"]),
            "prior_brand_purchases": (
                0 if scenario == "new_customers" else int(r["prior_brand_purchases"])
            ),
        })
    return {"request_id": f"{scenario}-{i}", "shopper": shopper,
            "candidates": candidates, "slots": 2}


def main():
    scenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
    if scenario not in ("normal", "new_customers"):
        sys.exit("scenario must be 'normal' or 'new_customers'")

    rng = np.random.default_rng(SEED)
    data = pd.read_parquet(DATA_PATH)

    with httpx.Client(base_url=API_URL, timeout=5) as client:
        for i in range(N_REQUESTS):
            rows = data.sample(CANDIDATES_PER_REQUEST,
                               random_state=int(rng.integers(1_000_000)))
            response = client.post("/v1/rank", json=make_request(i, rows, scenario, rng))
            response.raise_for_status()

        drift = client.get("/drift").json()
        latency = client.get("/metrics").json()["rank_latency_ms"]

    print(f"\nSent {N_REQUESTS} '{scenario}' requests")
    print(f"Latency (ms): {latency}")
    print(f"\nDRIFT STATUS: {drift['status'].upper()}  (rows checked: {drift['rows']})")
    for feature, r in drift["features"].items():
        flag = "  <-- " + r["status"].upper() if r["status"] != "ok" else ""
        print(f"  {feature:<24} PSI {r['psi']:>6.3f}{flag}")


if __name__ == "__main__":
    main()