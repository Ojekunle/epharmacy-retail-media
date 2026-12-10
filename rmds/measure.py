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


def main():
    df = pd.read_parquet(DATA_PATH)

    result = lift_test(df["converted"], df["treatment"])
    print("Conversion lift test")
    print(f"  holdout conversion : {result['mean_holdout']:.2%}")
    print(f"  ad-shown conversion: {result['mean_shown']:.2%}")
    print(f"  absolute lift      : {result['abs_lift']:+.2%} "
          f"(95% CI {result['ci_low']:+.2%} to {result['ci_high']:+.2%})")
    print(f"  relative lift      : {result['rel_lift']:+.1%}")
    print(f"  p-value            : {result['p_value']:.2g}")

    # Sanity check, only possible with simulated data:
    print(f"  true average uplift: {df['true_uplift'].mean():+.2%}")


if __name__ == "__main__":
    main()