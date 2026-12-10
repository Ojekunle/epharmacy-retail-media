"""Predict the effect of an ad for each shopper (uplift modelling).

T-learner: train one model on shoppers who saw the ad and one on the
holdout. Predicted uplift = P(buy | ad) - P(buy | no ad).

We compare targeting rules (if the ad can only be shown to a share of
shoppers, which rule captures the most extra purchases?), log the run to
MLflow, and save the model and a model card for the real-time API.

Usage:
    python -m rmds.uplift
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = "data/ad_requests.parquet"
MODEL_DIR = Path("models")
TARGET_SHARE = 0.30   # show the ad to the top 30% of shoppers
SEED = 42

# --- MLflow ------------------------------------------------------------------
# A local SQLite database stores runs. On Databricks this would be the
# built-in tracking server instead; the code stays the same.
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "sponsored-products-uplift"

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


def save_model(model, metrics, n_train, version):
    """Save the model and a model card describing it."""
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "uplift_model.joblib")

    card = {
        "model_version": version,
        "model_type": "T-learner (2x LightGBM)",
        "features": FEATURES,
        "params": MODEL_PARAMS,
        "train_rows": n_train,
        "metrics": metrics,
    }
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2))


def main():
    df = pd.read_parquet(DATA_PATH)
    train, test = train_test_split(df, test_size=0.3, random_state=SEED)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    with mlflow.start_run(run_name=f"t-learner-{version}"):
        # --- What went in: settings and data --------------------------------
        mlflow.log_params(MODEL_PARAMS)
        mlflow.log_params({
            "model_type": "t_learner",
            "features": ",".join(FEATURES),
            "train_rows": len(train),
            "test_rows": len(test),
        })

        model = TLearner().fit(
            train[FEATURES],
            train["treatment"].to_numpy(),
            train["converted"].to_numpy(),
        )

        # --- Evaluate targeting rules on the test set -------------------------
        true_uplift = test["true_uplift"].to_numpy()
        scores = {
            "uplift model (T-learner)": model.predict_uplift(test[FEATURES]),
            "purchase probability": model.predict_p_ad(test[FEATURES]),
            "random": np.random.default_rng(SEED).random(len(test)),
        }

        print(f"Show the ad to the top {TARGET_SHARE:.0%} of shoppers. "
              f"Share of all extra purchases captured:")
        captured = {}
        for name, score in scores.items():
            captured[name] = share_of_uplift_captured(score, true_uplift)
            print(f"  {name:<26}{captured[name]:6.0%}")

        corr = np.corrcoef(scores["uplift model (T-learner)"], true_uplift)[0, 1]
        print(f"\nCorrelation of predicted vs true uplift: {corr:.2f}")

        # --- What came out: metrics and the model -----------------------------
        metrics = {
            "captured_top30_uplift": round(captured["uplift model (T-learner)"], 3),
            "captured_top30_purchase_prob": round(captured["purchase probability"], 3),
            "captured_top30_random": round(captured["random"], 3),
            "corr_with_true_uplift": round(float(corr), 3),
        }
        mlflow.log_metrics(metrics)

        save_model(model, metrics, len(train), version)
        mlflow.log_artifact(str(MODEL_DIR / "uplift_model.joblib"))
        mlflow.log_artifact(str(MODEL_DIR / "model_card.json"))

        print(f"\nSaved model version {version} to {MODEL_DIR}/ and logged run to MLflow")


if __name__ == "__main__":
    # Import from the package so the model is saved as rmds.uplift.TLearner,
    # not __main__.TLearner, which the API couldn't load.
    from rmds.uplift import main as _main
    _main()