# evidence/

Exports from the local `docker compose` deployment (offline mode, development CSV). No replay evidence exists yet because the
instructor API is only available at the later replay session; replay logs (`predictions.jsonl`, `agent_receipts.jsonl`,
snapshots) are written to the `evidence` Docker volume and must be exported after that session.

| File | What it shows |
|---|---|
| `model_manifest.json` | serving model: version, SHA-256, trained_through, dataset hash, DVC tag/md5, MLflow run id, validation metrics |
| `model/<version>.joblib` | the serving model artifact itself; its SHA-256 equals `model_sha256` in `model_manifest.json` (verified) |
| `mlflow_runs.json` | export of MLflow experiment `nvda-direction`: serving-model runs plus an initial run on `data-v1` and a subsequent run on `data-v2` |
| `agent_events.offline.jsonl` | agent trace of the offline start-up (train, promote initial model, validate, drift check, predict) |
| `prediction_latest.offline.json` | `GET /prediction/latest` from the running service |
| `metrics.snapshot.txt` | `GET /metrics` Prometheus exposition from the running service |
| `alert_delivery.md` | redacted Alertmanager -> Slack delivery evidence (firing + resolved, 0 failures) |
| `replay_rehearsal/` | full replay rehearsal against the HTTP mock: 45/45 submissions accepted, 232 evidence receipts, drift -> retrain -> gate (see its README for caveats) |
| `test_run.container.txt` | output of `docker compose exec app make test` (46 passed) |

