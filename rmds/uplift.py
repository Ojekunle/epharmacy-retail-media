"""Predict the effect of an ad for each shopper (uplift modelling).

T-learner: train one model on shoppers who saw the ad and one on the
holdout. Predicted uplift = P(buy | ad) - P(buy | no ad).

We then compare targeting rules: if the ad can only be shown to a share of
shoppers, which rule captures the most extra (incremental) purchases?

Usage:
    python -m rmds.uplift
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = "data/ad_requests.parquet"
TARGET_SHARE = 0.30   # show the ad to the top 30% of shoppers
SEED = 42

FEATURES = [
    "tenure_days",
    "orders_90d",
    "app_user",
    "affinity_match",
    "prior_brand_purchases",
    "price_eur",
]

# Purchases of one brand are rare (~5%), so we keep trees small and leaves
# large to avoid fitting noise.
MODEL_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=500,
    random_state=SEED,
    verbose=-1,
)


class TLearner:
    """Two-model uplift learner: uplift = mu1(x) - mu0(x)."""

    def fit(self, X, treatment, y):
        """Fit one outcome model per group.

        Args:
            X: Feature matrix.
            treatment: 1 = ad shown, 0 = holdout.
            y: 1 if the shopper bought the brand.
        """
        shown = treatment == 1
        self.model_ad = LGBMClassifier(**MODEL_PARAMS).fit(X[shown], y[shown])
        self.model_no_ad = LGBMClassifier(**MODEL_PARAMS).fit(X[~shown], y[~shown])
        return self

    def predict_p_ad(self, X):
        """P(buy | ad shown)."""
        return self.model_ad.predict_proba(X)[:, 1]

    def predict_uplift(self, X):
        """P(buy | ad) - P(buy | no ad)."""
        return self.predict_p_ad(X) - self.model_no_ad.predict_proba(X)[:, 1]


def share_of_uplift_captured(score, true_uplift, share=TARGET_SHARE):
    """Share of all achievable extra purchases captured by targeting the
    top `share` of shoppers ranked by `score`.

    Uses `true_uplift`, which only exists in simulated data. On real data
    you would use a Qini curve on the holdout instead.
    """
    k = int(len(score) * share)
    top = np.argsort(-score)[:k]       # indices of the k highest scores
    return true_uplift[top].sum() / true_uplift.sum()


def main():
    df = pd.read_parquet(DATA_PATH)
    train, test = train_test_split(df, test_size=0.3, random_state=SEED)

    model = TLearner().fit(
        train[FEATURES],
        train["treatment"].to_numpy(),
        train["converted"].to_numpy(),
    )

    true_uplift = test["true_uplift"].to_numpy()
    scores = {
        "uplift model (T-learner)": model.predict_uplift(test[FEATURES]),
        "purchase probability": model.predict_p_ad(test[FEATURES]),
        "random": np.random.default_rng(SEED).random(len(test)),
    }

    print(f"Show the ad to the top {TARGET_SHARE:.0%} of shoppers. "
          f"Share of all extra purchases captured:")
    for name, score in scores.items():
        captured = share_of_uplift_captured(score, true_uplift)
        print(f"  {name:<26}{captured:6.0%}")

    corr = np.corrcoef(scores["uplift model (T-learner)"], true_uplift)[0, 1]
    print(f"\nCorrelation of predicted vs true uplift: {corr:.2f}")


if __name__ == "__main__":
    main()