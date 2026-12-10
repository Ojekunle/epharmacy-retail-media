"""Tests for the simulator and the measurement functions."""
import numpy as np

from rmds.measure import lift_test
from rmds.simulate import simulate


def test_lift_test_finds_a_known_effect():
    # Build data where we know the true lift is exactly 2 percentage points.
    rng = np.random.default_rng(0)
    n = 200_000
    t = (rng.random(n) > 0.1).astype(int)
    y = (rng.random(n) < 0.05 + 0.02 * t).astype(int)

    result = lift_test(y, t)

    assert result["ci_low"] < 0.02 < result["ci_high"]
    assert result["p_value"] < 0.01


def test_no_effect_is_not_significant():
    rng = np.random.default_rng(1)
    n = 200_000
    t = (rng.random(n) > 0.1).astype(int)
    y = (rng.random(n) < 0.05).astype(int)   # same rate in both groups

    assert lift_test(y, t)["p_value"] > 0.01


def test_holdout_never_clicks_or_pays():
    df = simulate(n=20_000)
    holdout = df[df["treatment"] == 0]

    assert holdout["clicked"].sum() == 0
    assert holdout["ad_cost_eur"].sum() == 0


def test_holdout_share_is_about_ten_percent():
    df = simulate(n=50_000)
    assert abs((1 - df["treatment"].mean()) - 0.10) < 0.01