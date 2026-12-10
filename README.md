# Retail media incrementality & real-time ad ranking for an e-pharmacy

**Question:** do sponsored-product ads on an e-pharmacy webshop actually *cause*
extra sales, and can we show ads where they make a difference rather than to
shoppers who would buy anyway?

Built end to end on simulated data (real customer data can't be shared): a
ghost-ad holdout experiment, incrementality measurement, an uplift model, and a
real-time ranking API with tests, Docker and CI.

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
- Scoring latency of a few milliseconds.
- `GET /health` reports the live model version from the model card.

## Project structure

```
rmds/
  simulate.py   synthetic ad requests with a randomized ghost-ad holdout
  measure.py    lift test, ROAS three ways, credit by customer segment
  uplift.py     T-learner uplift model, targeting comparison, model card
  api.py        FastAPI real-time ranking service
tests/          pytest: measurement, simulator, API contract and compliance
Dockerfile      self-contained image (simulates data and trains on build)
.github/        CI: install, train, test, build Docker image on every push
```

## Run it

```bash
pip install -r requirements.txt
python -m rmds.simulate     # generate data
python -m rmds.measure      # incrementality analysis
python -m rmds.uplift       # train uplift model
uvicorn rmds.api:app        # start API -> http://127.0.0.1:8000/docs
pytest -v                   # run tests
```

Or with Docker:

```bash
docker build -t epharmacy-retail-media .
docker run -p 8000:8000 epharmacy-retail-media
```

## Next steps

- X-learner: better suited to a small (10%) control group than the T-learner.
- Qini curves: evaluate uplift models on real data, where the true effect is unknown.
- CUPED: use pre-period spend to tighten confidence intervals.
- Drift monitoring on live request features, with retraining triggers.
- Port the measurement to PySpark on Databricks for the full request log.
