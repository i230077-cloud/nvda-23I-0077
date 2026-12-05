# DECISIONS.md — alternatives, risks, debugging, policy rationale

## 1. Problem framing
Binary classification of `close[t+1] > close[t]` (ties DOWN). Daily direction is close to a coin flip, so the
service reports calibrated probabilities (Brier/log-loss primary, accuracy secondary) and is honest about a small edge.

## 2. Data and validation (`src/data.py`)
| Choice | Alternatives | Why |
|---|---|---|
| Reject, never repair, invalid rows (null/NaN, non-positive price, OHLC inconsistency, negative/fractional volume, bad date, duplicate date) | Interpolate/forward-fill | Spec: "reject unsafe data rather than fabricate observations" |
| Duplicate date → both rows dropped and reported | Keep last | We cannot tell which duplicate is right; the next snapshot may repair it |
| If the **as_of bar** is invalid → ABSTAIN `INVALID_DATA`; invalid *older* rows are ignored and the valid history is kept separately | Abstain on any issue | One bad old row should not stop service; the forecast depends on the latest bar |
| Latest snapshot overwrites stored values for dates it covers; older valid bars survive if the snapshot row is malformed | Append whole window | Spec: snapshot is authoritative, corrections may arrive |
| Dataset: NVDA rows of `all_stocks_5yr.csv` (2013-02-08 → 2018-02-07), `Name` column dropped, close used as supplied | Re-adjust prices | Spec: do not adjust a second time |

DVC: `data-v1` = first 1000 sessions (initial snapshot), `data-v2` = all 1259 (changed snapshot). Remote `dvc-store/`
is committed so retrieval needs no external storage.

## 3. Features and model (`src/features.py`, `src/train.py`)
- 11 features, all computed from rows ≤ t (log returns 1/2/5/10d, 5/20d volatility, intraday range, overnight gap,
  20d log-volume z-score, 10d MA ratio, 5d up-fraction). Leakage test: altering all future rows must not change features at t.
- Candidates: standardized logistic regression (C=0.1) vs. sigmoid-calibrated gradient boosting. Chosen by **expanding-window
  walk-forward Brier** on the last 40% of data (5 folds). Metrics logged to MLflow with the naive baseline
  (mean of last 60 labels, clipped [0.05, 0.95], same as the instructor baseline).
- Observed edge on the development data is small (Brier 0.2474 vs 0.2498 baseline). We do not claim more.

## 4. Drift / bias policy (`src/drift.py`, frozen)
- **Data drift:** PSI with 5 quantile bins fixed from the training data, on log-return, intraday range and log-volume over the
  last 60 sessions (≥ 30 required). Drift when ≥ 2 of 3 features exceed PSI 0.25 (conventional "significant shift";
  5 bins keep PSI noise ~0.07 at n=60). Malformed rows are handled by validation, not counted as drift.
- **Bias:** mean Brier of the last 30 matured predictions > 0.30 (n ≥ 20). A constant 0.5 forecast scores 0.25.
- Labels mature only when the target bar becomes visible; stats are never updated earlier.
- A *new* alert = rising edge, or a persisting alert after 20 further events. Each new alert automatically triggers retraining.

## 5. Retraining, quality gate, promotion (`src/lifecycle.py`, frozen)
- Candidate = incumbent's family fitted on all labeled visible history except the most recent 60 sessions, evaluated on that tail.
- **Promote only if** candidate Brier ≤ incumbent Brier − 0.01 **and** ≤ baseline Brier + 0.002 (holdout n = 60, ≥ 300 labeled rows required).
  Otherwise REJECT and the incumbent keeps serving. Passing candidates are refit on all labeled data and become the serving model atomically.
- If labeled data is insufficient the attempt is recorded as `TRAIN/BLOCKED`; the request stays pending and resumes automatically on later events.
- Fallback: every promotion stores the previous manifest; `ModelStore.load` verifies the SHA-256 and falls back to the previous
  artifact if the new one is corrupt; a failed promotion reverts the manifest.
- The incumbent may have seen part of the holdout; this can only make the gate stricter.

## 6. Agent and submission protocol (`src/agent.py`)
- Policy agent (no LLM): every event runs FETCH → VALIDATE → DRIFT_CHECK → (RETRAIN_REQUESTED/TRAIN/QUALITY_CHECK/PROMOTE|REJECT) → PREDICT|ABSTAIN → SUBMIT, each logged to `agent_events.jsonl` and queued for `POST /v1/agent-events`.
- Idempotence: the exact envelope is persisted (`state.json`) **before** POST; an event with a receipt is never decided again; after a crash the same envelope is resent. Retries: 429/503/transport until the deadline (Retry-After honoured); 401/403/409/422 are logged, not retried.
- Retraining runs in a background thread, so polling and on-time submissions continue.
- Central evidence is delivered after the prediction (never delaying it), from an outbox rebuilt on restart from local logs minus recorded receipts.
- `DRIFT_UNSAFE` abstention is intentionally not used: drift is reported (`drift_detected=true`) and the serving model keeps predicting while retraining runs, because no abstention is allowed for ordinary uncertainty alone.

## 7. Risks and how they were handled
| Risk | Handling / evidence |
|---|---|
| Duplicate or conflicting submissions | `test_repeated_poll_is_not_a_new_event_and_restart_keeps_decision`, `test_restart_after_failed_send_resends_identical_payload`, `test_conflict_is_not_blindly_retried` |
| Leakage | `tests/test_features.py` |
| Weak predictive signal | Reported honestly; baseline comparison in every MLflow run |
| Malformed data during replay | parametrized abstention tests; repaired-bar test |
| Retrain makes things worse | quality gate + rejection test; fallback tests |
| Secrets | `.env` git-ignored, webhook read from environment, `api_url_file` for Alertmanager, no token in logs |

## 8. Debugging log (real issues found while building)
1. **Model version collision** — two models trained in the same second shared a name/path, so a promotion overwrote the artifact it
   was meant to keep as fallback. Found by `test_better_candidate_promoted_and_serving`; fixed with a random suffix in `fit_and_save`.
2. **Gate too permissive** — with `MIN_IMPROVE=0.002` a candidate was promoted on a 0.006 Brier difference, which is noise at n=60.
   Raised to 0.01 and re-ran the scenarios (a 4× volatility shift still promotes: incumbent Brier 0.41 vs 0.25).
3. **Test fixture leaked time** — an early test replayed 2016 data against a model trained through 2017; the `trained_through <= as_of`
   assertion caught it. Fixture now warms up after the model's training window, as the real replay does after the CSV's last date.
4. **Malformed `docker.list`** — the PDF's line-wrapped apt source line broke `apt update`; removed and rewritten before installing Docker.
5. A test compared against a list element that the test itself had mutated (repaired-bar test); fixed by capturing the original value first.

## 9. Known limitations
- No guarantee of returns; research service only. Daily direction is nearly unpredictable; expect Brier ≈ baseline.
- Features computed over contiguous valid history; a dropped invalid row slightly perturbs rolling windows.
- Slack delivery needs a real webhook in `.env`; see README "Alert evidence".
