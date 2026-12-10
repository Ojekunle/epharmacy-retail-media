"""Simulate sponsored-product ad requests for an e-pharmacy webshop.

Each row is one ad request: a customer opens a category page and one
sponsored product is eligible to appear.

Why synthetic data: real customer data can't leave the company, and with
simulated data we know the true effect of every ad, so we can check whether
our measurement and models recover it.

Usage:
    python -m rmds.simulate
"""
import numpy as np
import pandas as pd


def sigmoid(x):
    """Convert log-odds to a probability between 0 and 1."""
    return 1 / (1 + np.exp(-x))


def simulate(n=300_000, seed=42):
    """Generate `n` simulated ad requests.

    Args:
        n: Number of ad requests (rows).
        seed: Random seed, so every run produces the same data.

    Returns:
        DataFrame, one row per ad request:
            tenure_days            Days since first order. Exponential
                                   (right-skewed): many new customers, a long
                                   tail of loyal ones. Clipped to 1-3000.
            orders_90d             Orders in the last 90 days (Poisson count).
            app_user               1 if the request came from the mobile app.
            affinity_match         1 if the page is the customer's favourite
                                   category.
            prior_brand_purchases  Past purchases of the advertised brand
                                   (Poisson count).
            price_eur              Price of the advertised product (EUR).
            bid_eur                Cost per click (CPC) the brand pays (EUR).
    """
    rng = np.random.default_rng(seed)

    # --- Customer and context features ---------------------------------------
    df = pd.DataFrame({
        "tenure_days": rng.exponential(400, n).clip(1, 3000).astype(int),
        "orders_90d": rng.poisson(1.0, n),
        "app_user": rng.binomial(1, 0.45, n),
        "affinity_match": rng.binomial(1, 0.5, n),
        "prior_brand_purchases": rng.poisson(0.6, n),
        "price_eur": rng.uniform(4, 40, n).round(2),
        "bid_eur": rng.uniform(0.25, 1.2, n).round(2),
    })

    return df


if __name__ == "__main__":
    # Runs only when the file is executed directly, not when it's imported.
    df = simulate()
    print(df.head())
    print(df.describe().round(2))