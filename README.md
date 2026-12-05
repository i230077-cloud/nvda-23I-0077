# NVDA Market Intelligence (`nvda-23I-0077`)

Self-operating MLOps service that estimates P(NVDA closes higher next session) and, in replay mode,
polls the instructor API, submits predictions automatically, detects drift and retrains with a quality gate.
Simulated research service only — not investment advice; no guarantee of returns.

## Status
Phase 0 (repo + plan) done. Everything below marked *planned* is not implemented yet.

## Project plan
Full plan, time budget and risks: [PLAN.md](PLAN.md). Summary:

| # | Phase | Status |
|---|-------|--------|
| 0 | Repo, plan, data extract, env template | done |
| 1 | Data pipeline, validation, DVC v1/v2 snapshots | planned |
| 2 | Features, chronological model, MLflow runs | planned |
| 3 | REST API (`/health /ready /prediction/latest /metrics /agent/status`) | planned |
| 4 | Agent: replay listener, idempotent submit, evidence logs, mock server | planned |
| 5 | Drift, auto-retrain, quality gate, promotion/rollback | planned |
| 6 | Docker, Compose, Prometheus/Grafana/Alertmanager → Slack | planned |
| 7 | GitHub Actions: test, build, publish image | planned |
| 8 | DECISIONS.md, prompts.jsonl, submission.json, challenge.md | planned |

## Data
`data/nvda.csv` (1259 rows, 2013-02-08 → 2018-02-07) is the NVDA-only extract of the instructor's
`all_stocks_5yr.csv`, columns `date,open,high,low,close,volume`. It is gitignored and will be tracked by DVC.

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
| (next)  | docs: add README with plan and commit history |

Run `git log --oneline` for the authoritative list.
