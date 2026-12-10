"""Simulate sponsored-product ad requests for an e-pharmacy webshop.

Each row is one ad request: a customer opens a category page and one
sponsored product is eligible to appear. A random 10% of requests form a
"ghost ad" holdout: the ad wins the slot and is logged, but is not shown.
Comparing shown vs. held-out requests measures the causal effect of the ad.

Why synthetic data: real customer data can't leave the company, and with
simulated data we know the true effect of every ad, so we can check whether
our measurement and models recover it.

Usage:
    python -m rmds.simulate
"""
import numpy as np
import pandas as pd

# --- Experiment design -------------------------------------------------------
HOLDOUT_SHARE = 0.10      # share of requests where the ad is held out (ghost ad)
NEW_CUSTOMER_DAYS = 90    # customers younger than this count as "new"

# --- Purchase model (log-odds scale) -----------------------------------------
BASE_INTERCEPT = -4.6     # gives a realistic 1-5% chance of buying a given brand


def sigmoid(x):
    """Convert log-odds to a probability between 0 and 1."""
    return 1 / (1 + np.exp(-x))


def simulate(n=300_000, seed=42):
    """Generate `n` simulated ad requests with a randomized ghost-ad holdout.

    Args:
        n: Number of ad requests (rows).
        seed: Random seed, so every run produces the same data.

    Returns:
        DataFrame, one row per ad request.

        Customer and context features (model inputs):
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

        Experiment and outcome:
            treatment              1 = ad shown, 0 = ghost-ad holdout.
            converted              1 if the customer bought the brand.

        Evaluation only (never a model input):
            true_uplift            P(buy | ad) - P(buy | no ad). Known only
                                   because the data is simulated.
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

    # --- Randomized treatment assignment --------------------------------------
    # A coin flip decides who sees the ad, so both groups are alike on average
    # and any difference in purchases is caused by the ad.
    df["treatment"] = (rng.random(n) >= HOLDOUT_SHARE).astype(int)

    loyal = (df["prior_brand_purchases"] > 0).astype(int)
    new = (df["tenure_days"] < NEW_CUSTOMER_DAYS).astype(int)

    # --- Purchase probability WITHOUT the ad (log-odds) -----------------------
    # Loyal brand buyers have a high baseline: they buy anyway.
    base = (
        BASE_INTERCEPT
        + 1.5 * loyal
        + 0.5 * df["affinity_match"]
        + 0.3 * np.log1p(df["orders_90d"])
        + 0.15 * df["app_user"]
    )

    # --- Effect of showing the ad (log-odds), never negative ------------------
    # Persuadables (new customers, favourite category) get the biggest push.
    # "Sure things" (loyal buyers) barely move.
    effect = np.maximum(
        0.1
        + 0.55 * df["affinity_match"]
        + 0.55 * new
        - 0.95 * loyal
        + 0.15 * df["app_user"],
        0,
    )

    p_no_ad = sigmoid(base)
    p_ad = sigmoid(base + effect)
    df["true_uplift"] = p_ad - p_no_ad

    # Each row's outcome is drawn from the probability of its own group.
    p_buy = np.where(df["treatment"] == 1, p_ad, p_no_ad)
    df["converted"] = (rng.random(n) < p_buy).astype(int)

    return df


if __name__ == "__main__":
    # Runs only when the file is executed directly, not when it's imported.
    df = simulate()
    print("Conversion rate by group (0 = holdout, 1 = ad shown):")
    print(df.groupby("treatment")["converted"].mean().round(4))
    print()
    loyal = df["prior_brand_purchases"] > 0
    print("Loyal vs not: conversion and true uplift")
    print(df.groupby(loyal)[["converted", "true_uplift"]].mean().round(4))