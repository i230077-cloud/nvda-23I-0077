"""Serving-model store (versioned, reloadable, with fallback) and the retrain/quality-gate/promote flow.

Quality gate (frozen): fit a candidate of the incumbent's family on all labeled history except the most
recent HOLDOUT sessions, then compare on that held-out tail. Promote only if
  candidate Brier <= incumbent Brier - MIN_IMPROVE   (clearly better than what is serving), and
  candidate Brier <= up-fraction baseline Brier + BASELINE_SLACK  (not worse than the naive forecast).
The incumbent may have seen part of the holdout, which only makes the gate stricter.
"""
import json
import os
import threading

import joblib
import numpy as np
from sklearn.metrics import brier_score_loss

from . import train
from .data import canonical_sha256, file_sha256, to_bars
from .evidence import utcnow
from .features import FEATURES, training_frame

HOLDOUT = 60
MIN_ROWS = 300
MIN_IMPROVE = 0.01
BASELINE_SLACK = 0.002


class ModelStore:
    def __init__(self, model_dir):
        self.dir = model_dir
        self.lock = threading.RLock()
        self.manifest = None
        self.model = None
        self.fallback_used = False
        self.load()

    @property
    def ready(self):
        return self.model is not None

    @property
    def version(self):
        return self.manifest["model_version"] if self.manifest else None

    def _load_one(self, m):
        if file_sha256(m["model_path"]) != m["model_sha256"]:
            raise ValueError("model hash mismatch")
        return joblib.load(m["model_path"])

    def load(self):
        mp = os.path.join(self.dir, "manifest.json")
        if not os.path.exists(mp):
            return False
        with open(mp) as f:
            m = json.load(f)
        with self.lock:
            for cand, fb in ((m, False), (m.get("previous"), True)):
                if not cand:
                    continue
                try:
                    self.model, self.manifest, self.fallback_used = self._load_one(cand), cand, fb
                    return True
                except Exception:
                    continue
            self.model = self.manifest = None
            return False

    def predict_proba_up(self, x):
        with self.lock:
            return float(self.model.predict_proba(x)[:, 1][0])

    def promote(self, new):
        """Atomically make `new` the serving model; revert to the old one if it cannot be loaded."""
        with self.lock:
            old = self.manifest
            new = {**new, "previous": {k: v for k, v in old.items() if k != "previous"} if old else None}
            train.write_manifest(new, self.dir)
            try:
                model = self._load_one(new)
            except Exception:
                if old:
                    train.write_manifest(old, self.dir)
                raise
            self.model, self.manifest, self.fallback_used = model, new, False
            with open(os.path.join(self.dir, "promotions.jsonl"), "a") as f:
                f.write(json.dumps({"timestamp_utc": utcnow(), "old_version": old and old["model_version"],
                                    "old_sha256": old and old["model_sha256"], "new_version": new["model_version"],
                                    "new_sha256": new["model_sha256"], "mlflow_run_id": new["mlflow_run_id"],
                                    "trained_through": new["trained_through"]}) + "\n")


def _brier(y, p):
    return float(brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))


def attempt_retrain(store, hist, data_version="visible-history"):
    """Returns {"outcome": blocked|rejected|promoted|failed, "details": {...}}."""
    frame = training_frame(hist)
    if len(frame) < MIN_ROWS:
        return {"outcome": "blocked", "details": {"labeled_rows": len(frame), "required_rows": MIN_ROWS}}
    try:
        tr, ho = frame.iloc[:-HOLDOUT], frame.iloc[-HOLDOUT:]
        family = (store.manifest or {}).get("family", "logreg")
        cand = train.candidates()[family]().fit(tr[FEATURES], tr["label"])
        yh = ho["label"].values
        base_p = float(np.clip(tr["label"].tail(60).mean(), 0.05, 0.95))
        cb = _brier(yh, cand.predict_proba(ho[FEATURES])[:, 1])
        bb = _brier(yh, np.full(len(yh), base_p))
        ib = _brier(yh, store.model.predict_proba(ho[FEATURES])[:, 1]) if store.ready else None
        passed = cb <= bb + BASELINE_SLACK and (ib is None or cb <= ib - MIN_IMPROVE)
        details = {"family": family, "holdout_rows": len(ho), "train_rows": len(tr),
                   "candidate_brier": cb, "incumbent_brier": ib, "baseline_brier": bb,
                   "criteria": {"min_improve_vs_incumbent": MIN_IMPROVE, "max_over_baseline": BASELINE_SLACK},
                   "passed": passed, "label_cutoff": str(frame["date"].iloc[-1].date()),
                   "data_version": data_version}
        train.log_run(f"retrain-candidate-{family}", {"model": family, "data_version": data_version,
                                                       "gate_passed": passed},
                      {"holdout_brier": cb, "incumbent_holdout_brier": ib if ib is not None else -1,
                       "baseline_holdout_brier": bb})
        if not passed:
            return {"outcome": "rejected", "details": details}
        manifest = train.fit_and_save(frame, hist, family, {"brier": cb}, {"brier": bb}, data_version,
                                      canonical_sha256(to_bars(hist)), store.dir)
        old = store.manifest
        store.promote(manifest)
        details.update(old_version=old and old["model_version"], old_sha256=old and old["model_sha256"],
                       new_version=manifest["model_version"], new_sha256=manifest["model_sha256"],
                       serving=store.version == manifest["model_version"])
        return {"outcome": "promoted", "details": details}
    except Exception as e:
        return {"outcome": "failed", "details": {"error": repr(e)}}
