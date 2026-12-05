"""Operational agent: observes events, chooses tools (fetch/validate/drift/retrain/predict/submit/abstain),
persists traces and submissions, and survives restarts without changing an accepted decision.

States: idle | waiting | processing | retraining | closed | finished | error.
"""
import math
import threading
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import drift, lifecycle, metrics, train
from .client import MarketClient
from .data import COLUMNS, canonical_sha256, validate_bars
from .evidence import Evidence, utcnow
from .notify import Notifier
from .features import FEATURES, make_features

MIN_HISTORY = 40
REALERT_EVENTS = 20  # re-raise a persisting drift alert (and retrain) after this many events
MAX_DETAIL_ISSUES = 20


def _parse(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None


class Agent:
    def __init__(self, settings, store=None, client=None, sleep=time.sleep, retrain_async=True):
        settings.validate()
        self.s = settings
        self.sleep = sleep
        self.retrain_async = retrain_async
        self.ev = Evidence(settings.evidence_path, settings.roll_no,
                           settings.session_id if settings.data_mode == "replay" else "offline")
        self.notifier = Notifier(settings.evidence_path)
        self.store = store or lifecycle.ModelStore(settings.model_dir)
        self.client = client or (MarketClient(settings.market_api_url, settings.market_api_token)
                                 if settings.data_mode == "replay" else None)
        self.lock = threading.RLock()
        st = self.ev.load_state()
        self.state = {"events": {}, "history": {}, "pending_outcomes": [], "matured": [], "drifted": False,
                      "events_since_alert": 0, "retrain_pending": None, "last_envelope": None,
                      "last_event_id": None, "last_receipt_id": None, "last_action": None, **st}
        self.status_state = "idle"
        self.retrain_thread = None
        self.poll_seconds = settings.poll_seconds
        self.finished = False
        self.warmed = False
        self.outbox = []
        if settings.data_mode == "replay":
            done = {r["payload"]["evidence_id"] for r in self.ev.read_jsonl("agent_receipts.jsonl")
                    if r.get("receipt")}
            self.outbox = [r for r in self.ev.read_jsonl("agent_events.jsonl") if r["evidence_id"] not in done]
        if self.store.ready:
            metrics.MODEL_INFO.labels(self.store.version).set(1)

    # ---------- bookkeeping ----------
    def _save(self):
        self.ev.save_state(self.state)

    def emit(self, event_id, action, outcome, details):
        rec = self.ev.log_event(event_id, action, outcome, self.store.version, details)
        with self.lock:
            self.state["last_action"] = action
            if self.s.data_mode == "replay":
                self.outbox.append(rec)
        return rec

    def status(self):
        return {"roll_no": self.s.roll_no, "last_event_id": self.state["last_event_id"],
                "state": self.status_state, "last_action": self.state["last_action"],
                "model_version": self.store.version, "drift_detected": self.state["drifted"],
                "last_receipt_id": self.state["last_receipt_id"]}

    # ---------- bootstrap ----------
    def bootstrap(self):
        """Ensure a serving model exists (train from the offline CSV if not) and, offline, score the last bar."""
        if not self.store.ready:
            self.status_state = "retraining"
            train.MLFLOW_URI = train.os.environ.get("MLFLOW_TRACKING_URI", train.MLFLOW_URI)
            from .data import file_sha256
            ver = f"sha256:{file_sha256(self.s.dataset_path)[:12]}"
            self.emit(None, "TRAIN", "STARTED", {"reason": "no serving model", "dataset": self.s.dataset_path})
            m = train.train_and_register(self.s.dataset_path, ver, self.s.model_dir)
            self.store.load()
            metrics.MODEL_INFO.labels(self.store.version).set(1)
            self.emit(None, "PROMOTE", "INITIAL_MODEL", {"new_version": m["model_version"],
                                                          "new_sha256": m["model_sha256"],
                                                          "mlflow_run_id": m["mlflow_run_id"],
                                                          "validation": m["validation"]})
        self.status_state = "idle"
        if self.s.data_mode == "offline" and self.s.dataset_path and not self.state["last_envelope"]:
            self.decide(pd.read_csv(self.s.dataset_path).to_dict("records"), None, None, None)
            self.notifier.publish(self.state["last_envelope"])

    # ---------- decision ----------
    def _merge_history(self, valid_df):
        h = self.state["history"]
        for r in valid_df.to_dict("records"):
            d = r["date"].strftime("%Y-%m-%d")
            h[d] = {k: (int(r[k]) if k == "volume" else float(r[k])) for k in COLUMNS[1:]}

    def _hist_df(self):
        rows = [{"date": d, **v} for d, v in sorted(self.state["history"].items())]
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def _mature(self, hist):
        close = {d.strftime("%Y-%m-%d"): c for d, c in zip(hist["date"], hist["close"])}
        keep = []
        for o in self.state["pending_outcomes"]:
            if o["target_date"] in close and o["as_of"] in close:
                y = int(close[o["target_date"]] > close[o["as_of"]])
                self.state["matured"].append({"as_of": o["as_of"], "p": o["p"], "y": y,
                                              "brier": (o["p"] - y) ** 2})
            else:
                keep.append(o)
        self.state["pending_outcomes"] = keep
        self.state["matured"] = self.state["matured"][-500:]
        b = [m["brier"] for m in self.state["matured"]]
        metrics.MATURED.set(len(b))
        if b:
            metrics.ROLLING_BRIER.set(float(np.mean(b[-drift.BRIER_WINDOW:])))

    def _envelope(self, event_id, session_id, as_of, target, status, direction, p, reason, data_sha, drifted):
        m = self.store.manifest if self.store.ready else None
        return {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": session_id,
                "event_id": event_id, "symbol": "NVDA", "as_of": as_of, "target_date": target,
                "status": status, "direction": direction, "probability_up": p,
                "model_version": m["model_version"] if m else None,
                "model_sha256": m["model_sha256"] if m else None,
                "trained_through": m["trained_through"] if m else None,
                "data_sha256": data_sha, "drift_detected": bool(drifted), "reason_code": reason}

    def decide(self, raw_bars, event_id, as_of, target, session_id=None):
        """Run FETCH-result → VALIDATE → DRIFT_CHECK → (RETRAIN) → PREDICT/ABSTAIN. Returns the envelope."""
        sid = session_id if session_id is not None else "offline"
        try:
            data_sha = canonical_sha256(raw_bars)
        except Exception:
            data_sha = None
        v = validate_bars(raw_bars)
        if v.issues:
            metrics.VALIDATION_FAILURES.inc()
            self.emit(event_id, "VALIDATE", "FAILED", {"n_issues": len(v.issues),
                                                       "issues": [list(i) for i in v.issues[:MAX_DETAIL_ISSUES]]})
        else:
            self.emit(event_id, "VALIDATE", "OK", {"n_bars": len(v.valid)})
        if as_of is None and len(v.valid):  # offline: score the final visible bar
            as_of = v.valid["date"].iloc[-1].strftime("%Y-%m-%d")
        have = set(v.valid["date"].dt.strftime("%Y-%m-%d")) if len(v.valid) else set()
        if as_of not in have:
            return self._abstain(event_id, sid, as_of, target, "INVALID_DATA", data_sha, "latest bar invalid/missing")
        self._merge_history(v.valid)
        hist = self._hist_df()
        self._mature(hist)
        if len(hist) < MIN_HISTORY:
            return self._abstain(event_id, sid, as_of, target, "INSUFFICIENT_DATA", data_sha, f"{len(hist)} bars")
        d = self._drift_step(event_id, hist)
        if not self.store.ready:
            return self._abstain(event_id, sid, as_of, target, "MODEL_UNAVAILABLE", data_sha, "no model", d["drifted"])
        row = make_features(hist[hist["date"] <= pd.Timestamp(as_of)]).iloc[-1]
        x = row[FEATURES].astype(float)
        if x.isna().any():
            return self._abstain(event_id, sid, as_of, target, "INSUFFICIENT_DATA", data_sha, "features NaN", d["drifted"])
        try:
            p = self.store.predict_proba_up(pd.DataFrame([x.values], columns=FEATURES))
        except Exception as e:
            return self._abstain(event_id, sid, as_of, target, "MODEL_UNAVAILABLE", data_sha, repr(e), d["drifted"])
        if not math.isfinite(p) or not 0 <= p <= 1:
            return self._abstain(event_id, sid, as_of, target, "MODEL_UNAVAILABLE", data_sha, "bad probability", d["drifted"])
        env = self._envelope(event_id, sid, as_of, target, "PREDICTED", "UP" if p > 0.5 else "DOWN", p, "OK",
                             data_sha, d["drifted"])
        self.emit(event_id, "PREDICT", "PREDICTED", {"probability_up": p, "direction": env["direction"],
                                                      "as_of": as_of})
        if target:
            self.state["pending_outcomes"].append({"as_of": as_of, "target_date": target, "p": p})
        metrics.LAST_PROB.set(p)
        self.state["last_envelope"] = env
        self._save()
        return env

    def _abstain(self, event_id, sid, as_of, target, reason, data_sha, why, drifted=None):
        drifted = self.state["drifted"] if drifted is None else drifted
        env = self._envelope(event_id, sid, as_of, target, "ABSTAINED", None, None, reason, data_sha, drifted)
        self.emit(event_id, "ABSTAIN", reason, {"reason": why})
        self.state["last_envelope"] = env
        self._save()
        return env

    # ---------- drift + retraining ----------
    def _drift_step(self, event_id, hist):
        ref = (self.store.manifest or {}).get("reference")
        b = [m["brier"] for m in self.state["matured"]]
        d = drift.check_drift(hist, ref, b)
        for k, v in d["psi"].items():
            metrics.PSI.labels(k).set(v)
        prev = self.state["drifted"]
        self.state["drifted"] = d["drifted"]
        metrics.DRIFT.set(1 if d["drifted"] else 0)
        self.emit(event_id, "DRIFT_CHECK", "DETECTED" if d["drifted"] else "CLEAR",
                  {k: d[k] for k in ("statistic", "threshold", "window", "psi", "rolling_brier", "n_matured",
                                     "brier_threshold", "kind", "min_features")})
        self.state["events_since_alert"] += 1
        new_alert = d["drifted"] and (not prev or self.state["events_since_alert"] >= REALERT_EVENTS)
        if new_alert:
            self.state["events_since_alert"] = 0
            rec = self.emit(event_id, "RETRAIN_REQUESTED", "TRIGGERED",
                            {"trigger": "drift", "kind": d["kind"], "statistic": d["statistic"],
                             "threshold": d["threshold"]})
            self.state["retrain_pending"] = {"event_id": event_id, "trigger_evidence_id": rec["evidence_id"]}
        if self.state["retrain_pending"] and not (self.retrain_thread and self.retrain_thread.is_alive()):
            self._start_retrain(hist)
        self._save()
        return d

    def _start_retrain(self, hist):
        job = dict(self.state["retrain_pending"])
        snap = hist.copy()
        if self.retrain_async:
            self.retrain_thread = threading.Thread(target=self._retrain_job, args=(job, snap), daemon=True)
            self.retrain_thread.start()
        else:
            self._retrain_job(job, snap)

    def _retrain_job(self, job, hist):
        prev_state = self.status_state
        self.status_state = "retraining"
        eid, trig = job["event_id"], job["trigger_evidence_id"]
        ver = f"visible-history:{len(hist)}rows-to-{hist['date'].iloc[-1].date()}"
        res = lifecycle.attempt_retrain(self.store, hist, ver)
        out, det = res["outcome"], {**res["details"], "trigger_evidence_id": trig}
        if out == "blocked":
            metrics.RETRAIN_BLOCKED.inc()
            self.emit(eid, "TRAIN", "BLOCKED", det)  # stays pending; retried automatically on later events
        else:
            self.state["retrain_pending"] = None
            metrics.RETRAINS.labels(out).inc()
            if out == "failed":
                self.emit(eid, "TRAIN", "FAILED", det)
            else:
                self.emit(eid, "TRAIN", "COMPLETED", {"data_version": det.get("data_version"),
                                                      "label_cutoff": det.get("label_cutoff"),
                                                      "trigger_evidence_id": trig})
                self.emit(eid, "QUALITY_CHECK", "PASS" if det["passed"] else "FAIL", det)
                if out == "promoted":
                    metrics.MODEL_INFO.labels(self.store.version).set(1)
                    self.emit(eid, "PROMOTE", "SERVING", det)
                    self.state["drifted"] = False  # new reference; re-evaluated on next event
                else:
                    self.emit(eid, "REJECT", "INCUMBENT_RETAINED", det)
        self.status_state = prev_state if prev_state != "retraining" else "idle"
        self._save()

    # ---------- submission ----------
    def submit(self, event_id, payload, deadline):
        """POST the exact persisted envelope; retry transient failures until the deadline."""
        recs = self.state["events"].setdefault(event_id, {})
        recs["payload"], recs["receipt"] = payload, recs.get("receipt")
        self._save()  # persist before sending
        attempt = 0
        limit = _parse(deadline)
        while True:
            attempt += 1
            status, receipt, err, retry_after = None, None, None, None
            try:
                r = self.client.post("/v1/predictions", payload)
                status = r.status_code
                body = r.json() if r.content else {}
                retry_after = r.headers.get("Retry-After")
                if status in (200, 201) and body.get("receipt_id"):
                    receipt = body
                else:
                    err = f"http {status}: {body}"
            except Exception as e:
                err = repr(e)
            self.ev.log_prediction(event_id, attempt, payload, status, receipt, err)
            if receipt:
                recs["receipt"] = receipt
                self.state["last_receipt_id"] = receipt["receipt_id"]
                metrics.PREDICTIONS.labels(payload["status"]).inc()
                self.notifier.publish(payload)
                self.emit(event_id, "SUBMIT", "ACCEPTED", {"receipt_id": receipt["receipt_id"], "attempt": attempt,
                                                           "http_status": status})
                self._save()
                return receipt
            metrics.SUBMISSION_FAILURES.inc()
            transient = status is None or status in (429, 503)
            now = datetime.now(timezone.utc)
            if not transient or (limit and now >= limit) or (not limit and attempt >= 3) or attempt >= 50:
                self.emit(event_id, "ERROR", "SUBMIT_FAILED", {"http_status": status, "error": err, "attempt": attempt})
                self._save()
                return None
            self.sleep(min(float(retry_after), 5) if retry_after else min(0.5 * attempt, 2))

    # ---------- evidence delivery ----------
    def flush_evidence(self, max_items=25):
        if not self.client:
            return
        for rec in list(self.outbox)[:max_items]:
            payload = {"schema_version": "1.0", **{k: rec[k] for k in (
                "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action", "outcome",
                "model_version", "details")}}
            status = receipt = err = None
            try:
                r = self.client.post("/v1/agent-events", payload)
                status = r.status_code
                body = r.json() if r.content else {}
                if status in (200, 201) and body.get("receipt_id"):
                    receipt = body
                else:
                    err = f"http {status}: {body}"
            except Exception as e:
                err = repr(e)
            self.ev.log_agent_receipt(payload, status, receipt, err)
            if receipt or (status is not None and status not in (429, 503) and status >= 400):
                self.outbox.remove(rec)  # delivered, or permanently rejected (logged)
            if not receipt:
                metrics.EVIDENCE_FAILURES.inc()
            if status in (429, 503) or status is None:
                break

    # ---------- replay listener ----------
    def _get_json(self, resp):
        if resp.status_code != 200:
            raise RuntimeError(f"http {resp.status_code}")
        return resp.json()

    def tick(self):
        """One poll iteration of the listener (safe to call repeatedly)."""
        try:
            sess = self._get_json(self.client.get_session())
        except Exception as e:
            self.emit(None, "ERROR", "SESSION_POLL_FAILED", {"error": repr(e)})
            return
        self.poll_seconds = sess.get("poll_seconds") or self.s.poll_seconds
        phase = sess.get("phase")
        if phase == "WAITING":
            self.status_state = "waiting"
            if not self.warmed:
                self._warmup()
        elif phase == "OPEN" and sess.get("event_id"):
            self._open(sess)
        elif phase == "CLOSED":
            self.status_state = "closed"
        elif phase == "FINISHED" and not self.finished:
            self._finish()
        self.flush_evidence()

    def _warmup(self):
        try:
            snap = self._get_json(self.client.get_bars(self.s.bars_limit))
            self._merge_history(validate_bars(snap.get("bars", [])).valid)
            self.warmed = True
            self.emit(None, "FETCH", "WARMUP", {"n_bars": len(snap.get("bars", []))})
            self._save()
        except Exception as e:
            self.emit(None, "ERROR", "WARMUP_FAILED", {"error": repr(e)})

    def _open(self, sess):
        eid = sess["event_id"]
        rec = self.state["events"].get(eid)
        if rec and rec.get("receipt"):
            return  # already accepted: never decide twice
        t0 = time.perf_counter()
        self.status_state = "processing"
        self.state["last_event_id"] = eid
        if rec and rec.get("payload"):  # restart between persist and receipt: resend identical payload
            self.submit(eid, rec["payload"], sess.get("deadline_utc"))
            self.status_state = "idle"
            return
        try:
            snap = self._get_json(self.client.get_bars(self.s.bars_limit))
        except Exception as e:
            self.emit(eid, "ERROR", "FETCH_FAILED", {"error": repr(e)})
            return
        if (snap.get("session_id"), snap.get("event_id"), snap.get("as_of")) != (
                sess.get("session_id"), eid, sess.get("as_of")):
            self.emit(eid, "FETCH", "MISMATCH_REPOLL", {"session": sess.get("event_id"), "bars": snap.get("event_id")})
            return
        bars = snap.get("bars", [])
        self.ev.save_snapshot(eid, snap)
        self.emit(eid, "FETCH", "OK", {"n_bars": len(bars), "as_of": snap["as_of"]})
        env = self.decide(bars, eid, sess["as_of"], sess.get("next_session"), sess["session_id"])
        self.submit(eid, env, sess.get("deadline_utc"))
        metrics.EVENTS.inc()
        metrics.LATENCY.observe(time.perf_counter() - t0)
        self.status_state = "idle"

    def _finish(self):
        try:
            snap = self._get_json(self.client.get_bars(self.s.bars_limit))
            hist_valid = validate_bars(snap.get("bars", [])).valid
            self._merge_history(hist_valid)
            self._mature(self._hist_df())
            self.emit(None, "FETCH", "FINAL_SNAPSHOT", {"n_bars": len(snap.get("bars", []))})
        except Exception as e:
            self.emit(None, "ERROR", "FINAL_FETCH_FAILED", {"error": repr(e)})
        self.finished = True
        self.status_state = "finished"
        self._save()

    def run_forever(self, stop=lambda: False):
        while not stop():
            self.tick()
            self.sleep(self.poll_seconds)
