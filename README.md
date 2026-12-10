# Retail media incrementality & real-time ad ranking for an e-pharmacy

**Question:** do sponsored-product ads on an e-pharmacy webshop actually *cause*
extra sales, and can we show ads where they make a difference rather than to
shoppers who would buy anyway?

Built end to end on simulated data (real customer data can't be shared): a
ghost-ad holdout experiment, incrementality measurement, an uplift model, and a
real-time ranking API, operated like a production ML system: experiment
tracking, a model promotion gate, metrics, structured logs, drift monitoring,
tests, Docker and CI.

## Key findings

**1. The ads work.** A randomized 10% ghost-ad holdout shows conversion rising
from 4.08% to 5.18%: **+1.10 pp (95% CI +0.86 to +1.34 pp), +27% relative**.
The true simulated effect (+1.00 pp) sits inside the interval.

**2. Standard ROAS metrics mislead.**

| Method | ROAS |
|---|---|
| View-through (saw ad, bought) | 71.6x |
| Last-click attributed | 6.3x |
| **Incremental (holdout test)** | **14.7x** (95% CI 11.0x - 18.4x) |

Last-click is wrong in both directions: it credits loyal buyers who would have
bought anyway, and misses shoppers who saw the ad, didn't click, and bought.

**3. Last-click credits the wrong customers.**

| Segment | Share of requests | Last-click credit | Real extra sales |
|---|---|---|---|
| Loyal brand buyers | 45% | **76%** | **15%** |
| New customers (<90 days) | 11% | 8% | **37%** |
| Other | 44% | 16% | 47% |

A brand optimizing on last-click would pour budget into the customers the ad
changes least.

**4. Targeting by uplift captures 2x the value.** Showing the ad to only 30% of
shoppers:

| Targeting rule | Extra purchases captured |
|---|---|
| **Uplift model (T-learner)** | **60%** |
| Purchase probability | 37% |
| Random | 30% |

## Real-time ranking API

`POST /v1/rank` takes a shopper and candidate sponsored products and returns the
ads to show, ranked by **expected incremental sales** (predicted uplift x price).

- Prescription (Rx) products are never served. Advertising Rx medicines to
  consumers isn't allowed in the EU.
- Input validation with Pydantic (bad requests get a 422, not a crash).
- Scoring latency of a few milliseconds (p50 ~1-2 ms locally).

| Endpoint | Purpose |
|---|---|
| `POST /v1/rank` | Rank candidate sponsored products for one page view |
| `GET /health` | Liveness check and the live model version |
| `GET /metrics` | Request counts, 4xx vs 5xx error rates, p50/p95/p99 latency |
| `GET /drift` | Live traffic vs. training data, PSI per feature |

## Operating the model in production

**Experiment tracking (MLflow).** Every training run logs its parameters,
metrics and model file. Example: 31-leaf trees captured 56% of uplift vs 60%
for 15 leaves; the uplift signal is weak relative to noise, so bigger trees
overfit. Same settings and seed reproduce identical results.

**Promotion gate.** Each run produces a *candidate* model. It only replaces the
live *champion* if it scores at least as well on the same test set; otherwise
it is rejected and tagged in MLflow. A worse model can't silently go live:

```
REJECTED: captured_top30_uplift 0.560 < champion 0.602. The API keeps serving the current model.
```

**Metrics.** `/metrics` separates client errors (4xx: bad input) from server
errors (5xx: our bugs) and reports latency as percentiles, because averages
hide the slow tail a shopper actually notices.

**Structured logs.** Every ranking decision is one JSON line with request ID,
model version, ads shown, ads outranked, Rx exclusions and latency, and no
personal data. Any single decision can be traced later:

```json
{"event": "rank", "request_id": "test-1", "model_version": "20261210-221458", "shown": ["C2", "C1"], "not_shown": ["C3"], "excluded_rx": ["RX1"], "latency_ms": 1.8}
```

**Drift monitoring.** At training time the model card stores a fingerprint of
each feature (decile buckets). The API keeps the last 3,000 scored rows and
compares them with the fingerprint using the Population Stability Index:
< 0.1 ok, 0.1-0.25 watch, > 0.25 alert (also written as a `drift_alert` log
line). `scripts/send_traffic.py` simulates normal traffic or a wave of brand-new
customers to test it.

## Project structure

```
rmds/
  simulate.py   synthetic ad requests with a randomized ghost-ad holdout
  measure.py    lift test, ROAS three ways, credit by customer segment
  uplift.py     T-learner, MLflow tracking, promotion gate, model card
  drift.py      reference profile and Population Stability Index
  api.py        FastAPI ranking service with metrics, logs and drift check
scripts/
  send_traffic.py   simulated traffic: normal or a new-customer wave
tests/          pytest: measurement, simulator, API contract and compliance
Dockerfile      self-contained image (simulates data and trains on build)
.github/        CI: install, train, test, build Docker image on every push
```

## Run it

```bash
pip install -r requirements.txt
python -m rmds.simulate     # generate data
python -m rmds.measure      # incrementality analysis
python -m rmds.uplift       # train, log to MLflow, promote if better
uvicorn rmds.api:app        # start API -> http://127.0.0.1:8000/docs
pytest -v                   # run tests

mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse training runs
python scripts/send_traffic.py normal               # traffic for /drift
python scripts/send_traffic.py new_customers        # simulate a shift
```

Or with Docker:

```bash
docker build -t epharmacy-retail-media .
docker run -p 8000:8000 epharmacy-retail-media
```

## Limitations and next steps

- **Simulated data.** The true effect is known here; on real data, uplift
  models are evaluated with Qini curves on the holdout instead.
- **Random train/test split.** Next: a time-based split (train on the past,
  test on the future) to rule out leakage.
- **Feature code is duplicated** in training and the API. Next: one shared
  feature module plus a test that proves they match (training/serving skew).
- **The gate compares on one metric.** Production gates also need a minimum
  improvement, segment-level checks, and a canary rollout on live traffic.
- **Metrics live in memory.** In production they'd be exported to Prometheus /
  Grafana or Azure Monitor.
- X-learner (better suited to a small 10% control group), CUPED, deployment to
  Azure Container Apps, load testing, and porting measurement to PySpark on
  Databricks.
