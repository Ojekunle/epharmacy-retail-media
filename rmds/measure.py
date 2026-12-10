"""Measure the incremental effect of sponsored-product ads.

Uses the randomized ghost-ad holdout from `rmds.simulate`: requests where the
ad was shown (treatment = 1) are compared with requests where it was held out
(treatment = 0). Because assignment is random, the difference is causal.

Usage:
    python -m rmds.measure
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = "data/ad_requests.parquet"
CONFIDENCE = 0.95
NEW_CUSTOMER_DAYS = 90


def lift_test(y, t, confidence=CONFIDENCE):
    """Difference in means between ad-shown and holdout, with a CI.

    Args:
        y: Outcome per request (e.g. converted 0/1, or revenue in EUR).
        t: Treatment flag per request (1 = ad shown, 0 = holdout).
        confidence: Confidence level for the interval.

    Returns:
        dict with the mean in each group, absolute and relative lift,
        confidence interval of the absolute lift, and p-value.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t)
    shown, holdout = y[t == 1], y[t == 0]

    lift = shown.mean() - holdout.mean()

    # Standard error of a difference between two independent means (Welch).
    se = np.sqrt(shown.var(ddof=1) / len(shown) + holdout.var(ddof=1) / len(holdout))

    z = stats.norm.ppf(1 - (1 - confidence) / 2)   # 1.96 for 95%
    p_value = 2 * (1 - stats.norm.cdf(abs(lift) / se))

    return {
        "mean_shown": shown.mean(),
        "mean_holdout": holdout.mean(),
        "abs_lift": lift,
        "rel_lift": lift / holdout.mean(),
        "ci_low": lift - z * se,
        "ci_high": lift + z * se,
        "p_value": p_value,
    }


def roas_comparison(df):
    """ROAS under three ways of crediting revenue to the ad.

    Args:
        df: Ad requests with treatment, clicked, revenue_eur, ad_cost_eur.

    Returns:
        dict with spend, view-through ROAS, last-click ROAS, incremental ROAS
        and the 95% CI of incremental ROAS.

    Notes:
        - View-through: all revenue from shoppers who saw the ad.
          Over-credits: most of them would have bought anyway.
        - Last-click: revenue from shoppers who clicked the ad.
          Wrong in both directions: credits loyal buyers who'd have bought
          anyway, misses shoppers persuaded by the ad who didn't click.
        - Incremental: (revenue per shown request - revenue per holdout
          request) x number of shown requests. The causal number.
    """
    shown = df[df["treatment"] == 1]
    spend = shown["ad_cost_eur"].sum()

    view_through_rev = shown["revenue_eur"].sum()
    last_click_rev = shown.loc[shown["clicked"] == 1, "revenue_eur"].sum()

    rev_lift = lift_test(df["revenue_eur"], df["treatment"])
    n_shown = len(shown)
    incremental_rev = rev_lift["abs_lift"] * n_shown

    return {
        "spend_eur": spend,
        "view_through_roas": view_through_rev / spend,
        "last_click_roas": last_click_rev / spend,
        "incremental_roas": incremental_rev / spend,
        "incremental_roas_ci": (
            rev_lift["ci_low"] * n_shown / spend,
            rev_lift["ci_high"] * n_shown / spend,
        ),
    }


def assign_segment(df):
    """Label each request as 'loyal', 'new' or 'other'.

    Order matters: a new customer who already bought the brand counts as loyal.
    """
    return np.select(
        [df["prior_brand_purchases"] > 0, df["tenure_days"] < NEW_CUSTOMER_DAYS],
        ["loyal", "new"],
        default="other",
    )


def credit_by_segment(df):
    """Compare last-click credit with true incremental revenue per segment.

    Args:
        df: Ad requests with treatment, clicked, revenue_eur, prior_brand_purchases,
            tenure_days.

    Returns:
        DataFrame with, per segment: share of requests, last-click revenue,
        incremental revenue, and each as a share of the total.
    """
    segment = assign_segment(df)
    rows = []
    for name, g in df.groupby(segment):
        shown = g[g["treatment"] == 1]
        holdout = g[g["treatment"] == 0]
        rows.append({
            "segment": name,
            "requests_share": len(g) / len(df),
            "last_click_rev": shown.loc[shown["clicked"] == 1, "revenue_eur"].sum(),
            # Same formula as incremental ROAS, but within the segment.
            "incremental_rev": (shown["revenue_eur"].mean()
                                - holdout["revenue_eur"].mean()) * len(shown),
        })
    out = pd.DataFrame(rows).set_index("segment").loc[["loyal", "new", "other"]]
    out["last_click_share"] = out["last_click_rev"] / out["last_click_rev"].sum()
    out["incremental_share"] = out["incremental_rev"] / out["incremental_rev"].sum()
    return out


def format_p_value(p):
    """Report tiny p-values as '< 0.001' instead of a misleading 0."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def main():
    df = pd.read_parquet(DATA_PATH)

    # --- Conversion lift ------------------------------------------------------
    result = lift_test(df["converted"], df["treatment"])
    print("Conversion lift test")
    print(f"  holdout conversion : {result['mean_holdout']:.2%}")
    print(f"  ad-shown conversion: {result['mean_shown']:.2%}")
    print(f"  absolute lift      : {result['abs_lift'] * 100:+.2f} pp "
          f"(95% CI {result['ci_low'] * 100:+.2f} to {result['ci_high'] * 100:+.2f} pp)")
    print(f"  relative lift      : {result['rel_lift']:+.1%}")
    print(f"  p-value            : {format_p_value(result['p_value'])}")
    # Sanity check, only possible with simulated data:
    print(f"  true average uplift: {df['true_uplift'].mean() * 100:+.2f} pp")
    print()

    # --- ROAS -----------------------------------------------------------------
    roas = roas_comparison(df)
    low, high = roas["incremental_roas_ci"]
    print(f"ROAS (ad spend EUR {roas['spend_eur']:,.0f})")
    print(f"  view-through : {roas['view_through_roas']:6.1f}x")
    print(f"  last-click   : {roas['last_click_roas']:6.1f}x")
    print(f"  incremental  : {roas['incremental_roas']:6.1f}x "
          f"(95% CI {low:.1f}x to {high:.1f}x)")
    print()

    # --- Who gets the credit --------------------------------------------------
    seg = credit_by_segment(df)
    print("Credit by segment")
    print(f"  {'segment':<8}{'requests':>10}{'last-click':>12}{'incremental':>13}")
    for name, r in seg.iterrows():
        print(f"  {name:<8}{r['requests_share']:>10.0%}"
              f"{r['last_click_share']:>12.0%}{r['incremental_share']:>13.0%}")


if __name__ == "__main__":
    main()