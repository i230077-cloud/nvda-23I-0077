# NVDA Market Intelligence (`nvda-23I-0077`)

Self-operating MLOps service that estimates P(NVDA closes higher next session) and, in replay mode,
polls the instructor API, submits predictions automatically, detects drift and retrains with a quality gate.
Simulated research service only — not investment advice; no guarantee of returns.

## Status
Phases 0 (repo + plan), 1 (data pipeline + DVC) and 2 (features + model + MLflow) done. Everything below marked *planned* is not implemented yet.

## Project plan
Full plan, time budget and risks: [PLAN.md](PLAN.md). Summary:

| # | Phase | Status |
|---|-------|--------|
| 0 | Repo, plan, data extract, env template | done |
| 1 | Data pipeline, validation, DVC v1/v2 snapshots | done |
| 2 | Features, chronological model, MLflow runs | done |
| 3 | REST API (`/health /ready /prediction/latest /metrics /agent/status`) | planned |
| 4 | Agent: replay listener, idempotent submit, evidence logs, mock server | planned |
| 5 | Drift, auto-retrain, quality gate, promotion/rollback | planned |
| 6 | Docker, Compose, Prometheus/Grafana/Alertmanager → Slack | planned |
| 7 | GitHub Actions: test, build, publish image | planned |
| 8 | DECISIONS.md, prompts.jsonl, submission.json, challenge.md | planned |

## Data
`data/nvda.csv` (1259 rows in v2, 2013-02-08 → 2018-02-07) is the NVDA-only extract of the instructor's
`all_stocks_5yr.csv`, columns `date,open,high,low,close,volume`. It is tracked by DVC (`data/nvda.csv.dvc`, remote `dvc-store/` is committed so data is retrievable offline):
- tag `data-v1`: first 1000 sessions (initial training snapshot)
- tag `data-v2`: all 1259 sessions (changed snapshot)

Reproduce a version: `git checkout data-v1 && dvc checkout` (use `git checkout main && dvc checkout` to return).
Validation rules live in `src/data.py` and are tested in `tests/test_data.py` (`python -m pytest tests`).

## Model
`src/features.py` builds 11 past-only features (returns, volatility, range, gap, volume z-score, MA ratio);
label = next close > close (ties DOWN). `src/train.py` compares logistic regression and calibrated gradient
boosting by expanding-window walk-forward Brier on the last 40% of data, logs every run to MLflow, saves the
winner and a manifest (`models/manifest.json`: version, SHA-256, trained_through, data hash, MLflow run id).
Train: `python -m src.train data/nvda.csv`. Out-of-sample edge is small (Brier 0.2474 vs 0.2498 baseline) —
daily direction is close to a coin flip; see limitations.

## Run (planned)
```
cp .env.example .env
docker compose up --build -d     # offline mode by default
make test
make train
```

## Commit history
Kept in sync with `git log`; each phase is committed separately.

| Commit | Message |
|--------|---------|
| 72009e7 | docs: add initial project plan, phases, time budget and risks |
| f9abcb4 | chore: add .env.example with required runtime variables |
| e8c3875 | docs: add README with plan summary and commit history |
| 86bb9a7 | feat(data): bar validation, canonical hashing and data-quality tests |
| 2d3e9d2 | data: init DVC, track v1 training snapshot (first 1000 sessions), local remote dvc-store |
| 8ec6a58 | data: DVC v2 changed snapshot (full 1259 sessions, adds 259 later rows) |
| c148927 | docs: mark phase 1 done, add .gitattributes for DVC store |
| (next)  | feat(model): leakage-safe features, walk-forward training, MLflow tracking and tests |

Run `git log --oneline` for the authoritative list.
