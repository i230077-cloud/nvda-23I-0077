# NVDA Market Intelligence (`nvda-23I-0077`)

Self-operating MLOps service that estimates P(NVDA closes higher next session). In replay mode it polls the
instructor API, submits one prediction (or abstention) per event, detects drift/bias, retrains automatically behind a
quality gate and reports operational evidence. Simulated research service only: not investment advice, no guarantee of returns.

## Status
Phases 0-8 done. Verified: 46 tests pass (host, inside the container via `make test`, and in GitHub Actions); `docker compose up`
brings up app, MLflow, Prometheus, Alertmanager and Grafana; CI builds and publishes `ghcr.io/i230077-cloud/nvda-23i-0077`.
**Replay rehearsal (mock, synthetic data):** 45/45 submissions accepted, 232 evidence receipts, drift detected and retrain gated; see [evidence/replay_rehearsal/README.md](evidence/replay_rehearsal/README.md).
**Not done:** `challenge.md` (placeholder until the instructor issues the
exercise), replay against the real instructor API (only the mock was used), cloud deployment (live on an Azure VM, see below). Evidence index: [evidence/README.md](evidence/README.md).

## Project plan
Full plan, time budget and risks: [PLAN.md](PLAN.md). Rationale, alternatives and the debugging log: [DECISIONS.md](DECISIONS.md).

| # | Phase | Status |
|---|-------|--------|
| 0 | Repo, plan, data extract, env template | done |
| 1 | Data pipeline, validation, DVC v1/v2 snapshots | done |
| 2 | Features, chronological model, MLflow runs | done |
| 3 | REST API (`/health /ready /prediction/latest /metrics /agent/status`) | done |
| 4 | Agent: replay listener, idempotent submit, evidence logs, mock server | done |
| 5 | Drift, auto-retrain, quality gate, promotion/rollback | done |
| 6 | Docker, Compose, Prometheus/Grafana/Alertmanager | done (Slack evidence pending webhook) |
| 7 | GitHub Actions: test, build, publish image | done (green on `889471b`) |
| 8 | DECISIONS.md, prompts.jsonl, submission.json, evidence/, challenge.md | done except challenge.md content |

## Architecture
```
 instructor API  <--poll/submit/evidence--  app (FastAPI :8000 + agent thread) --> /evidence (JSONL, snapshots, state)
                                              |  models volume (versioned .joblib + manifest.json + promotions.jsonl)
                                              +--> MLflow :5000 (runs, metrics, artifacts)
 Prometheus :9090 --scrapes--> app /metrics;  alert rules --> Alertmanager :9093 --> Slack webhook
 Grafana :3000 (provisioned dashboard "NVDA Market Intelligence - Operations")
```
| Module | Role |
|---|---|
| `src/data.py` | validation (reject, never repair), canonical SHA-256 |
| `src/features.py` | past-only features and next-close label |
| `src/train.py` | walk-forward model selection, MLflow runs, manifest |
| `src/drift.py` | PSI + rolling-Brier drift (frozen thresholds) |
| `src/lifecycle.py` | model store (SHA-checked, fallback), retrain + quality gate + promotion |
| `src/agent.py` | event loop, tools, idempotent submission, evidence delivery |
| `src/api.py` | student REST endpoints |

## Data
`data/nvda.csv` (1259 rows in v2, 2013-02-08 to 2018-02-07) is the NVDA-only extract of the instructor's
`all_stocks_5yr.csv`, columns `date,open,high,low,close,volume`. Tracked by DVC (`data/nvda.csv.dvc`); the DVC remote
`dvc-store/` is committed so data is retrievable offline:
- tag `data-v1`: first 1000 sessions (initial training snapshot)
- tag `data-v2`: all 1259 sessions (changed snapshot)

Reproduce a version: `git checkout data-v1 && dvc pull` (return with `git checkout main && dvc pull`).
After a fresh clone run `dvc pull` first.

## Start
```
cp .env.example .env          # set ROLL_NO; replay needs MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID
docker compose up --build -d  # offline mode by default; DATA_MODE=replay is a configuration-only switch
docker compose ps
docker compose down           # keeps named volumes
```
| Service | URL |
|---|---|
| Student API | http://localhost:8000 (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`) |
| MLflow | http://localhost:5000 |
| Prometheus / Alertmanager | http://localhost:9090 / http://localhost:9093 |
| Grafana | http://localhost:3000 (admin / admin, override with `GRAFANA_PASSWORD`) |

Offline mode never contacts the instructor API. Replay mode rejects missing credentials with a clear error and starts the
listener automatically at service start. If no model exists at start-up one is trained from `DATASET_PATH` and persisted;
later restarts reload it from the `models` volume.

## Test
```
docker compose exec app make test     # inside the deployment
python -m pytest -q                    # on the host (pip install -r requirements-dev.txt; dvc pull)
```
Tests cover data quality, date/label leakage, the prediction contract, duplicates/idempotence/restart, abstention on malformed
data, drift detection, retraining blocked-then-resumed, quality-gate promotion and rejection, and model fallback.

## Train
```
docker compose exec app make train    # or: python -m src.train data/nvda.csv
```
Writes `models/<version>.joblib` and `models/manifest.json` (version, SHA-256, `trained_through`, data hash, MLflow run id, metrics).

## Evidence and operation
Persistent under `EVIDENCE_PATH` (`/evidence` volume): `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`,
`snapshots/<event>.json` (raw snapshot as received), `state.json` (decisions, receipts, history). Model lifecycle:
`models/promotions.jsonl`. Details of every policy are in [DECISIONS.md](DECISIONS.md).

### Alert evidence
Set `SLACK_WEBHOOK_URL=<incoming webhook>` in `.env` (git-ignored, never commit it) and run `docker compose up -d`.
Delivery was demonstrated with a real alert: stopping the app fired Prometheus rule `NvdaAppDown`, Alertmanager sent the Slack
message, and restarting the app sent the resolved message (`alertmanager_notifications_total{integration="slack"} 2`, all failure
counters 0). Redacted procedure and counters: [evidence/alert_delivery.md](evidence/alert_delivery.md). Live delivery counters:
`http://localhost:9093/metrics`; active alerts: `http://localhost:9093/api/v2/alerts`.

## Live deployment (Azure VM, Central India)
Student API: **http://20.204.2.138:8000** (`/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics`, `/` with the "Get notified" popup).
The VM runs the full compose stack from the CI-published image `ghcr.io/i230077-cloud/nvda-23i-0077:latest` (a `compose.override.yaml` on the VM
swaps `build` for `image`, because building on the VM failed on pip/pypi timeouts). Only port 8000 is public; Grafana/Prometheus/MLflow are reachable by SSH tunnel.
Verified 2026-12-05: `/ready` -> `{"ready":true}`, `/prediction/latest` returns a `PREDICTED` envelope. Teardown after grading: `az group delete -n nvda-rg2 --yes --no-wait`.

## Cloud deployment scripts (Google Compute Engine / Azure)
One small VM runs the same compose stack (the replay agent must stay up for the whole session, so a serverless/scale-to-zero
service is a poor fit). From a machine with `gcloud` logged in (or Google Cloud Shell, uploading `nvda-bundle.tar.gz`):
```
bash deploy/make_bundle.sh                    # repo at HEAD + data/nvda.csv (no .env)
PROJECT=<gcp-project-id> bash deploy/gcp_deploy.sh
```
It creates the VM (e2-standard-2, Ubuntu 24.04), opens only TCP 8000 for the student API, installs Docker, uploads the bundle and
your private `.env`, and runs `docker compose up --build -d`. Grafana/Prometheus/MLflow stay private; use
`gcloud compute ssh nvda-mlops -- -L 3000:localhost:3000` to view them. For replay, edit `~/nvda/.env` on the VM
(`DATA_MODE=replay`, instructor URL/token/session) and run `sudo docker compose up -d`. Delete the VM and firewall rule after grading.
Azure alternative (works with Azure for Students credit, run in Azure Cloud Shell): `bash deploy/azure_deploy.sh`.
**Status: both scripts are written and syntax-checked; neither has been run against a real cloud account yet.**

## Container image
CI publishes every green push on `main` and every `v*` tag to GHCR: `ghcr.io/i230077-cloud/nvda-23i-0077`
(tags: commit SHA, `latest`, and the branch/tag name, e.g. `v1.0`). The image carries the OCI `source` label, so package access follows
this repository; set the package visibility in GitHub if others must pull it.

## Model result (development data)
Walk-forward Brier 0.2474 vs 0.2498 for the naive baseline. Daily direction is close to a coin flip; the edge is small and is
reported as such.

## Limitations
- No guarantee of returns; research service only. Expect probabilities near 0.5 and Brier close to the baseline.
- Drift thresholds are fixed heuristics validated on synthetic shifts, not on real replay data.
- A dropped invalid row slightly perturbs rolling-window features.
- Replay was only tested against a local mock of the contract. Slack delivery is evidenced by Alertmanager counters; confirming the messages in the channel is done by the channel owner.
- The GHCR image is private by default; change package visibility if others must pull it.

## Commit history
Kept in sync with `git log`; each phase is committed separately. `git log --oneline` is authoritative.

| Commit | Message |
|--------|---------|
| 72009e7 | docs: add initial project plan, phases, time budget and risks |
| f9abcb4 | chore: add .env.example with required runtime variables |
| e8c3875 | docs: add README with plan summary and commit history |
| 86bb9a7 | feat(data): bar validation, canonical hashing and data-quality tests |
| 2d3e9d2 | data: init DVC, track v1 training snapshot (first 1000 sessions), local remote dvc-store |
| 8ec6a58 | data: DVC v2 changed snapshot (full 1259 sessions, adds 259 later rows) |
| c148927 | docs: mark phase 1 done, add .gitattributes for DVC store |
| 252e1ad | feat(model): leakage-safe features, walk-forward training, MLflow tracking and tests |
| 1572dad | feat(lifecycle): PSI/Brier drift detection, quality-gated retraining, versioned model store with fallback |
| 6e13c8a | feat(agent): replay listener, idempotent submission, central evidence delivery, auto drift->retrain->promote/reject |
| 4298422 | feat(api): health, ready, prediction/latest, metrics and agent/status endpoints with contract tests |
| 5dfa1bb | feat(devops): Dockerfile, Compose stack, Prometheus/Alertmanager/Grafana configs, CI workflow, Makefile |
| c34e102 | docs: add DECISIONS.md (policy rationale, risks, debugging log) and prompts.jsonl |
| dda9ca9 | fix(data): restore byte-exact DVC v2 object (CRLF conversion had corrupted its hash, breaking dvc pull in CI) |
| e2464ea | build: install make in image, mount data for in-container tests; README with run/test/train/architecture |
| 889471b | fix(ci): valid smoke-test container name and logs on failure; README uses dvc pull to switch data versions |
| a2918fa | fix(compose): dedicated MLflow healthcheck (inherited app check made it unhealthy) |
| 49baeed | docs: submission.json, evidence export, challenge.md placeholder, PLAN evolution log, final README |
| 8ec0847 | docs: Alertmanager->Slack delivery evidence (redacted), README and evidence index updated |
| 272a415 | build: link GHCR package to the repo (OCI source label) and publish a ref-named image tag |
| f81ca83 | evidence: archive serving model artifact (SHA-256 matches manifest); mark *.joblib binary |
| k8s | bonus: `k8s/nvda.yaml` (PVC, Deployment with probes, Service) demonstrated on minikube, output in `evidence/k8s_minikube/` |
| rehearsal 2 | `evidence/replay_rehearsal2/`: fresh-state replay, 45/45 accepted, all 9 Grafana panels populated |
| notify | optional customer webhooks: `GET /` page with a "Get notified" popup, `POST/DELETE /subscribe`; every submitted prediction is POSTed to subscribers (`src/notify.py`) |
| (final) | docs: final commit table and release notes (tagged `v1.0`) |

## Optional: get notified by webhook
Open `http://<host>:8000/` and press **Get notified**, or call the API:

    curl -X POST http://<host>:8000/subscribe -H 'content-type: application/json' -d '{"url":"https://example.com/hook"}'
    curl -X DELETE http://<host>:8000/subscribe -H 'content-type: application/json' -d '{"url":"https://example.com/hook"}'

Each accepted prediction is POSTed as `{"event":"prediction","data":<envelope>}` (a `subscribed` test message is sent on signup). Delivery is
background, 5 s timeout, one retry, never blocks the agent; outcomes are counted in `nvda_notifications_total{outcome}`. Subscribers persist in
`/evidence/subscribers.json`. Safety: only public http(s) hosts are accepted (loopback/private/link-local rejected, redirects not followed),
max 20 subscribers. Set `NOTIFY_ALLOW_PRIVATE=1` for local testing only.
