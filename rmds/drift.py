"""Detect distribution shift between training data and live traffic.

At training time we store a reference profile of every feature: its decile
bucket edges and the share of rows in each bucket. In serving, recent
requests are bucketed the same way and compared with the Population
Stability Index (PSI):

    PSI = sum over buckets of (live% - train%) * ln(live% / train%)

Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 significant drift.
"""
import numpy as np

N_BUCKETS = 10
EPS = 1e-4          # avoids log(0) when a bucket is empty
WATCH, ALERT = 0.10, 0.25


def bucket_edges(values, n_buckets=N_BUCKETS):
    """Decile edges for a numeric feature.

    Binary or low-cardinality features (e.g. app_user) don't have 10
    distinct deciles, so they get one bucket per distinct value instead.
    """
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_buckets + 1)))
    if len(edges) < 3:
        distinct = np.unique(values)
        edges = np.concatenate([[distinct[0] - 0.5], distinct + 0.5])
    return edges


def share_per_bucket(values, edges):
    """Share of values in each bucket. Out-of-range values go to the end buckets."""
    clipped = np.clip(values, edges[0], edges[-1])
    counts, _ = np.histogram(clipped, bins=edges)
    return counts / max(counts.sum(), 1)


def reference_profile(df, features):
    """Fingerprint of the training data: bucket edges + shares per feature."""
    profile = {}
    for f in features:
        values = df[f].to_numpy(dtype=float)
        edges = bucket_edges(values)
        profile[f] = {
            "edges": edges.tolist(),
            "shares": share_per_bucket(values, edges).tolist(),
        }
    return profile


def psi(reference, live_values):
    """Population Stability Index of live values vs. one feature's reference."""
    edges = np.asarray(reference["edges"])
    expected = np.asarray(reference["shares"]) + EPS
    actual = share_per_bucket(np.asarray(live_values, dtype=float), edges) + EPS
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(score):
    if score < WATCH:
        return "ok"
    return "watch" if score < ALERT else "alert"