# Replay rehearsal against the HTTP mock (development evidence, not the real replay)

`bash scripts/run_rehearsal.sh` starts the compose stack with `DATA_MODE=replay` against `mock_market/server.py`, a student-built
HTTP mock of contract v1 (bearer auth, strict payload validation, timed events, idempotent receipts). The mock replays 45 events on
**synthetic** bars that continue after the CSV's last date: a malformed latest bar at event 3 and a 3x volatility/volume shift from event 6.
Run on 2026-12-05 against commit `e20dd11` + compose tweaks; the app trained its own initial model at start-up.

| Result | Value | Source |
|---|---|---|
| Events released / submissions accepted | 45 / 45 (all HTTP 201, none MISSED) | `mock_scoring_summary.json`, `predictions.jsonl` |
| Malformed event 3 | ABSTAINED `INVALID_DATA` (accepted), event 4 predicted again from the repaired snapshot | `agent_events.jsonl` |
| Central evidence | 232 items sent, 232 receipts, 0 errors | `agent_receipts.jsonl` |
| Drift | first `DRIFT_CHECK/DETECTED` at evt-0026 (PSI statistic 2.36 vs threshold 0.25); 20 detected, 24 clear | `agent_events.jsonl` |
| Automatic retrain | `RETRAIN_REQUESTED` -> `TRAIN/COMPLETED` -> `QUALITY_CHECK/FAIL` (candidate Brier 0.2541 vs incumbent 0.2594, margin needed 0.01) -> `REJECT/INCUMBENT_RETAINED`; serving model unchanged | `agent_events.jsonl` |
| Alertmanager -> Slack | 3 Slack notifications, all failure counters 0; `NvdaDriftDetected` still active at the end | `alertmanager_slack_counters.txt` |

## Read this before quoting the scores
- The data is synthetic, so accuracy 0.659, balanced accuracy 0.557 and Brier 0.2391 vs baseline 0.2504 (mock "skill score" 0.09/2)
  say nothing about real NVDA predictability. They only prove the scoring path works end to end.
- Detection took 20 events after the shift began because the drift window is the last 60 sessions of mostly pre-shift history.
- A **promotion** during replay was not observed in this run (the gate rejected the candidate). Promotion and fallback are covered by
  `tests/test_drift_lifecycle.py` and `tests/test_agent_adaptation.py`.
- Which Slack alerts fired besides drift is inferred from the counter (3); the Slack channel itself was not inspected.
