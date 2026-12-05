# PLAN.md — NVDA Market Intelligence (initial plan, 240 min)

Roll no: `23I-0077` (configurable via `ROLL_NO`). Stock: NVDA only. Task: P(next close > today's close).

## Goal
A self-operating service (not a notebook): offline mode on the supplied CSV, replay mode polling the
instructor API, automatic predict → submit → drift check → retrain → gated promote, with monitoring.

## Architecture (one app container + supporting services)
- `app` (FastAPI + background agent thread): data validation, features, model, agent policy, REST endpoints on :8000.
- `mlflow` (tracking server, SQLite/file backend on a named volume).
- `prometheus`, `alertmanager` (Slack webhook), `grafana` (provisioned dashboard).
- Named volumes for `/evidence`, models, MLflow, Prometheus, Grafana state.

## Phases and time budget
| # | Phase | Min | Deliverable |
|---|-------|----:|-------------|
| 0 | Repo, plan, data extract, env template | 15 | PLAN.md, README.md, .env.example, data/nvda.csv |
| 1 | Data pipeline + validation + DVC (v1 snapshot, v2 changed snapshot) | 30 | `src/data.py`, `.dvc` files, tests |
| 2 | Features + chronological model + MLflow runs | 35 | `src/features.py`, `src/train.py`, model manifest |
| 3 | REST API + metrics endpoints | 25 | `src/api.py`, contract tests |
| 4 | Agent: replay listener, idempotent submit, evidence logs, mock server | 40 | `src/agent.py`, `tests/mock_market.py` |
| 5 | Drift detection + auto-retrain + quality gate + promotion/rollback | 30 | `src/drift.py`, `src/lifecycle.py` |
| 6 | Docker, Compose, monitoring configs, Slack alert evidence | 30 | `Dockerfile`, `compose.yaml`, `monitoring/` |
| 7 | GitHub Actions (test, build, push GHCR) | 10 | `.github/workflows/ci.yml` |
| 8 | Docs, DECISIONS.md, prompts.jsonl, submission.json, challenge.md | 15 | final docs |
| - | Buffer / debugging / instructor exercise | 10 | |
| - | Bonus (only if time): Minikube manifests | - | `k8s/` |

## Key design decisions (justified in DECISIONS.md)
- Chronological split only (walk-forward); features use data through day t; label = close[t+1] > close[t], ties DOWN.
- CPU models: logistic regression baseline, then gradient boosting; pick by walk-forward log-loss/Brier. Calibrated probabilities.
- Drift: Population Stability Index / KS on returns, volatility, volume over a recent window vs. training reference, plus rolling Brier degradation on matured labels. Thresholds frozen in code.
- Quality gate: candidate must beat incumbent and the up-fraction baseline on a past-only holdout.
- Unsafe data → ABSTAINED (`INVALID_DATA`), never fabricated. Latest API snapshot is authoritative; raw snapshot archived.

## Risks
| Risk | Mitigation |
|------|-----------|
| Little time | Phase order puts mandatory contract behaviour before bonus; commit after each phase |
| Dataset prices look unadjusted (4:1 split 2021 is after data end) | Data ends 2018-02-07; use supplied close as-is per spec |
| No live API during dev | Local mock of the contract + replay fixtures |
| Duplicate submissions on restart | Persist envelope before POST; pending/receipt store keyed by event_id |
| Leakage | Dedicated pytest asserting features at t never use t+1 data |

## Evolution log
Updated at the end of each phase; see "Commit history" in README.md. The text above is the initial plan and is kept unchanged.

| Phase | What actually happened vs. the plan |
|---|---|
| 0 | As planned. Roll number `23I-0077` was inferred from the folder name; repo created locally first. |
| 1 | As planned. v1/v2 DVC snapshots are "first 1000 sessions" and "all 1259" because no other changed data exists. A CRLF conversion later corrupted the v2 object in Git (found by CI `dvc pull`), fixed in `dda9ca9`, tag `data-v2` moved. |
| 2 | As planned. Edge over the naive baseline is small (Brier 0.2474 vs 0.2498) and reported honestly. |
| 3-5 | Built together because the agent, API and lifecycle share state. Promotion margin raised from 0.002 to 0.01 after a test showed a noise-level promotion; model version names got a random suffix after a collision bug. |
| 6 | Compose stack verified with Docker Engine in WSL; native Prometheus/Grafana had to be stopped to free ports 9090/3000. MLflow service got its own healthcheck. |
| 7 | First CI run failed (`dvc pull`, corrupted object), second failed (invalid container name in the smoke test); third run passed tests, build, smoke test and GHCR publish. |
| 8 | `submission.json`, `evidence/` (model manifest, MLflow run export, offline traces, metrics snapshot), DECISIONS.md, prompts.jsonl written. `challenge.md` is a placeholder until the instructor's exercise is issued. |

Not done / deferred: Slack alert delivery evidence (needs a webhook), Kubernetes bonus, replay against the real instructor API.
