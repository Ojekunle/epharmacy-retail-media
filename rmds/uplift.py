"""Predict the effect of an ad for each shopper (uplift modelling).

T-learner: train one model on shoppers who saw the ad and one on the
holdout. Predicted uplift = P(buy | ad) - P(buy | no ad).

Every training run produces a *candidate* model. It is logged to MLflow and
only promoted to models/ (what the API serves) if it is at least as good as
the current *champion*. A worse model can never silently go live.

The model card also stores a reference profile of the training features,
which the API uses to detect drift in live traffic.

Usage:
    python -m rmds.uplift
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

from rmds.drift import reference_profile

DATA_PATH = "data/ad_requests.parquet"
MODEL_DIR = Path("models")                 # champion: what the API serves
CANDIDATE_DIR = MODEL_DIR / "candidate"    # output of the latest training run
TARGET_SHARE = 0.30   # show the ad to the top 30% of shoppers
SEED = 42

# --- Promotion gate ----------------------------------------------------------
GATE_METRIC = "captured_top30_uplift"      # higher is better

# --- MLflow ------------------------------------------------------------------
# A local SQLite database stores runs. On Databricks this would be the
# built-in tracking server and model registry instead.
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
# large to avoid fitting noise. Tested: 31 leaves captured 56% vs 60% for 15.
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


def save_model(model, metrics, train, version, directory):
    """Save the model and a model card (incl. drift reference) to `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "uplift_model.joblib")

    card = {
        "model_version": version,
        "model_type": "T-learner (2x LightGBM)",
        "features": FEATURES,
        "params": MODEL_PARAMS,
        "train_rows": len(train),
        "metrics": metrics,
        # Fingerprint of the training data, used by the API's /drift check.
        "reference_profile": reference_profile(train, FEATURES),
    }
    (directory / "model_card.json").write_text(json.dumps(card, indent=2))


def champion_score():
    """Gate metric of the model currently served, or None if there is none."""
    card_path = MODEL_DIR / "model_card.json"
    if not card_path.exists():
        return None
    return json.loads(card_path.read_text())["metrics"][GATE_METRIC]


def promote():
    """Copy the candidate over the champion. The API serves models/."""
    for name in ["uplift_model.joblib", "model_card.json"]:
        shutil.copy(CANDIDATE_DIR / name, MODEL_DIR / name)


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

        # --- What came out: metrics and the candidate model ------------------
        metrics = {
            "captured_top30_uplift": round(captured["uplift model (T-learner)"], 3),
            "captured_top30_purchase_prob": round(captured["purchase probability"], 3),
            "captured_top30_random": round(captured["random"], 3),
            "corr_with_true_uplift": round(float(corr), 3),
        }
        mlflow.log_metrics(metrics)

        save_model(model, metrics, train, version, CANDIDATE_DIR)
        mlflow.log_artifact(str(CANDIDATE_DIR / "uplift_model.joblib"))
        mlflow.log_artifact(str(CANDIDATE_DIR / "model_card.json"))

        # --- Promotion gate ---------------------------------------------------
        # Same seed and split for every run, so scores are comparable.
        new = metrics[GATE_METRIC]
        current = champion_score()

        if current is None or new >= current:
            promote()
            mlflow.set_tag("promotion", "promoted")
            print(f"\nPROMOTED: {GATE_METRIC} {new:.3f} "
                  f"(champion was {current if current is not None else 'none'})")
        else:
            mlflow.set_tag("promotion", "rejected")
            print(f"\nREJECTED: {GATE_METRIC} {new:.3f} < champion {current:.3f}. "
                  f"The API keeps serving the current model.")


if __name__ == "__main__":
    # Import from the package so the model is saved as rmds.uplift.TLearner,
    # not __main__.TLearner, which the API couldn't load.
    from rmds.uplift import main as _main
    _main()