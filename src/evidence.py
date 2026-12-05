"""Persistent evidence: JSONL logs required by the assignment and an atomic state file."""
import hashlib
import json
import os
import threading
from datetime import datetime, timezone


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Evidence:
    def __init__(self, path, roll_no, session_id):
        self.path, self.roll_no, self.session_id = path, roll_no, session_id
        self.lock = threading.RLock()
        os.makedirs(os.path.join(path, "snapshots"), exist_ok=True)
        self._n = 0

    def _append(self, name, obj):
        with self.lock, open(os.path.join(self.path, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")

    def read_jsonl(self, name):
        p = os.path.join(self.path, name)
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def log_prediction(self, event_id, attempt_no, payload, http_status, receipt, error):
        self._append("predictions.jsonl", {
            "timestamp_utc": utcnow(), "roll_no": self.roll_no, "session_id": self.session_id,
            "event_id": event_id, "attempt_no": attempt_no, "payload": payload,
            "http_status": http_status, "receipt": receipt, "error": error})

    def log_event(self, event_id, action, outcome, model_version, details):
        """Append to agent_events.jsonl; returns the record (with a unique evidence_id)."""
        with self.lock:
            self._n += 1
            ts = utcnow()
            eid = hashlib.sha256(f"{self.session_id}|{event_id}|{action}|{ts}|{self._n}|{os.getpid()}"
                                 .encode()).hexdigest()[:24]
            rec = {"timestamp_utc": ts, "roll_no": self.roll_no, "session_id": self.session_id,
                   "event_id": event_id, "action": action, "outcome": outcome,
                   "model_version": model_version, "details": details, "evidence_id": eid}
            self._append("agent_events.jsonl", rec)
            return rec

    def log_agent_receipt(self, payload, http_status, receipt, error):
        self._append("agent_receipts.jsonl", {"payload": payload, "http_status": http_status,
                                              "receipt": receipt, "timestamp_utc": utcnow(), "error": error})

    def save_snapshot(self, event_id, raw):
        """Archive the snapshot exactly as received; never overwrite an existing archive."""
        p = os.path.join(self.path, "snapshots", f"{event_id}.json")
        if not os.path.exists(p):
            with self.lock, open(p, "w", encoding="utf-8") as f:
                json.dump(raw, f, ensure_ascii=False)

    def load_state(self):
        p = os.path.join(self.path, "state.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def save_state(self, state):
        p = os.path.join(self.path, "state.json")
        with self.lock:
            with open(p + ".tmp", "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False)
            os.replace(p + ".tmp", p)
