"""Student-built mock of the instructor market API (contract v1) for development and rehearsal.

Runs as a real HTTP server so the agent's auth headers, JSON, retries and restarts are exercised over a network.
It releases events on a timer, injects a malformed bar and a volatility/volume regime shift, validates payloads the way the
contract describes, and scores the agent's forecasts at /_control/summary. Never used outside development.
"""
import hashlib
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

E = os.environ.get
TOKEN, ROLL, SID = E("MOCK_TOKEN", "demo-token"), E("MOCK_ROLL_NO", "23I-0077"), E("MOCK_SESSION_ID", "demo-01")
N_EVENTS, INTERVAL, WINDOW = int(E("MOCK_EVENTS", "45")), float(E("MOCK_INTERVAL", "8")), float(E("MOCK_WINDOW", "6"))
WARMUP_WAIT, POLL = float(E("MOCK_WARMUP_WAIT", "15")), int(E("MOCK_POLL", "2"))
SHIFT_AT, SHIFT_SCALE = int(E("MOCK_SHIFT_AT", "6")), float(E("MOCK_SHIFT_SCALE", "3.0"))
CORRUPT = {int(x) for x in E("MOCK_CORRUPT_EVENTS", "3").split(",") if x}
AUTO = E("MOCK_AUTO", "1") == "1"
CSV = E("MOCK_CSV", "/data/nvda.csv")
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT",
           "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
HEX = re.compile(r"^[0-9a-f]{64}$")
TS = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$")


def build_bars():
    hist = pd.read_csv(CSV).tail(750)
    rows_h = hist.to_dict("records")
    lr = np.log(hist["close"]).diff().dropna().tail(250)
    sigma, vol = float(lr.std()), float(hist["volume"].tail(250).mean())
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(pd.Timestamp(hist["date"].iloc[-1]) + pd.Timedelta(days=1), periods=N_EVENTS + 2)
    prev, cont = float(hist["close"].iloc[-1]), []
    for k, d in enumerate(dates):
        s = SHIFT_SCALE if k >= SHIFT_AT else 1.0
        o = prev
        c = o * math.exp(rng.normal(0.0005, sigma * s))
        h = max(o, c) * (1 + abs(rng.normal(0, 0.004 * s)))
        l = min(o, c) * (1 - abs(rng.normal(0, 0.004 * s)))
        o, c, h, l = (round(x, 4) for x in (o, c, h, l))
        h, l = max(h, o, c), min(l, o, c)
        cont.append({"date": d.strftime("%Y-%m-%d"), "open": o, "high": h, "low": l, "close": c,
                     "volume": int(vol * s * rng.lognormal(0, 0.2))})
        prev = c
    return rows_h, cont


HIST, CONT = build_bars()
LOCK = threading.RLock()
S = {"phase": "WAITING", "event": 0, "deadline": None, "preds": {}, "evidence": {}, "log": []}
app = FastAPI(title="mock market API")


def now():
    return datetime.now(timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def err(status, code, msg, headers=None):
    return JSONResponse({"error_code": code, "message": msg}, status_code=status, headers=headers)


def auth_bad(req):
    return None if req.headers.get("authorization") == f"Bearer {TOKEN}" else err(401, "UNAUTHORIZED", "bad token")


def refresh():
    if S["phase"] == "OPEN" and now() > S["deadline"]:
        S["phase"] = "CLOSED"


def visible():
    return HIST + CONT[: S["event"]]


def release():
    with LOCK:
        if S["event"] >= N_EVENTS:
            return False
        S["event"] += 1
        S["phase"], S["deadline"] = "OPEN", now() + timedelta(seconds=WINDOW)
        return True


def finish():
    with LOCK:
        S["phase"] = "FINISHED"


def runner():
    time.sleep(WARMUP_WAIT)
    for _ in range(N_EVENTS):
        release()
        time.sleep(INTERVAL)
    time.sleep(2)
    finish()


@app.on_event("startup")
def start():
    if AUTO:
        threading.Thread(target=runner, daemon=True).start()


def event_id():
    return f"evt-{S['event']:04d}" if S["phase"] == "OPEN" else None


@app.get("/v1/session")
def session(req: Request):
    if (e := auth_bad(req)):
        return e
    with LOCK:
        refresh()
        e_ = S["event"]
        started = e_ > 0
        open_ = S["phase"] == "OPEN"
        return {"session_id": SID, "symbol": "NVDA", "mode": "REPLAY", "phase": S["phase"],
                "as_of": CONT[e_ - 1]["date"] if started else None,
                "next_session": CONT[e_]["date"] if open_ else None, "event_id": event_id(),
                "deadline_utc": iso(S["deadline"]) if open_ else None, "poll_seconds": POLL,
                "evidence_deadline_utc": None}


@app.get("/v1/bars")
def bars(req: Request, limit: int = 750):
    if (e := auth_bad(req)):
        return e
    if not 1 <= limit <= 1500:
        return err(422, "INVALID_LIMIT", "limit must be 1-1500")
    with LOCK:
        refresh()
        b = [dict(x) for x in visible()[-limit:]]
        if S["phase"] == "OPEN" and S["event"] in CORRUPT and b:  # malformed latest bar, repaired in the next snapshot
            b[-1]["close"] = None
        started = S["event"] > 0
        return {"session_id": SID, "event_id": event_id(), "as_of": CONT[S["event"] - 1]["date"] if started else None,
                "bars": b}


def truth(e):  # event e (1-based): did the next session close above the as_of close?
    return int(CONT[e]["close"] > CONT[e - 1]["close"])


@app.post("/v1/predictions")
async def predictions(req: Request):
    if (e := auth_bad(req)):
        return e
    try:
        p = await req.json()
    except Exception:
        return err(422, "INVALID_JSON", "body is not JSON")
    with LOCK:
        refresh()
        keys = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
                "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
                "drift_detected", "reason_code"}
        if not isinstance(p, dict) or set(p) != keys or p["schema_version"] != "1.0" or p["symbol"] != "NVDA":
            return err(422, "INVALID_PAYLOAD", "envelope keys/schema_version/symbol")
        st = p["status"]
        if st == "PREDICTED":
            pu = p["probability_up"]
            ok = (isinstance(pu, (int, float)) and not isinstance(pu, bool) and math.isfinite(pu) and 0 <= pu <= 1
                  and p["direction"] == ("UP" if pu > 0.5 else "DOWN") and p["reason_code"] == "OK"
                  and all(isinstance(p[k], str) and HEX.match(p[k]) for k in ("model_sha256", "data_sha256"))
                  and isinstance(p["trained_through"], str) and p["trained_through"] <= p["as_of"] if p["as_of"] else False)
        elif st == "ABSTAINED":
            ok = (p["direction"] is None and p["probability_up"] is None and
                  p["reason_code"] in {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"})
        else:
            ok = False
        if not ok or not isinstance(p["drift_detected"], bool):
            return err(422, "INVALID_PAYLOAD", "status/direction/probability/hashes")
        if p["roll_no"] != ROLL or p["session_id"] != SID:
            return err(403, "IDENTITY_MISMATCH", "roll_no/session_id")
        old = S["preds"].get(p["event_id"])
        if old:
            return JSONResponse(old[1], status_code=200) if old[0] == p else err(409, "CONFLICT", "different payload")
        e_ = S["event"]
        if S["phase"] != "OPEN" or p["event_id"] != f"evt-{e_:04d}":
            return err(409, "STALE_EVENT", "event closed or not current")
        if p["as_of"] != CONT[e_ - 1]["date"] or p["target_date"] != CONT[e_]["date"]:
            return err(422, "DATE_MISMATCH", "as_of/target_date")
        rec = {"receipt_id": hashlib.md5(f"p{p['event_id']}".encode()).hexdigest(), "accepted_at": iso(now()),
               "status": "ACCEPTED"}
        S["preds"][p["event_id"]] = (p, rec, e_)
        return JSONResponse(rec, status_code=201)


@app.post("/v1/agent-events")
async def agent_events(req: Request):
    if (e := auth_bad(req)):
        return e
    raw = await req.body()
    if len(raw) > 64 * 1024:
        return err(413, "TOO_LARGE", "max 64 KiB")
    try:
        import json
        p = json.loads(raw)
    except Exception:
        return err(422, "INVALID_JSON", "body is not JSON")
    keys = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action", "outcome",
            "model_version", "details"}
    if (not isinstance(p, dict) or set(p) != keys or p["schema_version"] != "1.0" or p["action"] not in ACTIONS
            or not isinstance(p["evidence_id"], str) or not 0 < len(p["evidence_id"]) <= 128
            or not isinstance(p["timestamp_utc"], str) or not TS.match(p["timestamp_utc"])
            or not isinstance(p["outcome"], str) or not p["outcome"] or not isinstance(p["details"], dict)
            or not (p["model_version"] is None or isinstance(p["model_version"], str))
            or not (p["event_id"] is None or isinstance(p["event_id"], str))):
        return err(422, "INVALID_PAYLOAD", "evidence envelope")
    if p["roll_no"] != ROLL or p["session_id"] != SID:
        return err(403, "IDENTITY_MISMATCH", "roll_no/session_id")
    with LOCK:
        old = S["evidence"].get(p["evidence_id"])
        if old:
            return JSONResponse(old[1], status_code=200) if old[0] == p else err(409, "CONFLICT", "evidence_id reuse")
        rec = {"receipt_id": hashlib.md5(f"e{p['evidence_id']}".encode()).hexdigest(), "accepted_at": iso(now()),
               "status": "ACCEPTED"}
        S["evidence"][p["evidence_id"]] = (p, rec)
        return JSONResponse(rec, status_code=201)


@app.post("/_control/release")
def c_release():
    return {"released": release(), "event": S["event"]}


@app.post("/_control/finish")
def c_finish():
    finish()
    return {"phase": S["phase"]}


@app.get("/_control/summary")
def summary():
    """Scores the agent like the instructor would: coverage, accuracy, balanced accuracy and Brier vs. the baseline."""
    with LOCK:
        refresh()
        rows, ys, ps, base_l, model_l = [], [], [], [], []
        scored = min(S["event"], N_EVENTS)
        for e in range(1, scored + 1):
            eid = f"evt-{e:04d}"
            y = truth(e)
            rec = S["preds"].get(eid)
            clean = e not in CORRUPT
            hist = [b["close"] for b in (HIST + CONT[: e])][-61:]  # baseline: UP fraction of up to 60 labeled transitions
            ups = [int(b > a) for a, b in zip(hist[:-1], hist[1:])][-60:]
            base = min(max(sum(ups) / len(ups), 0.05), 0.95)
            if rec and rec[0]["status"] == "PREDICTED":
                pu = rec[0]["probability_up"]
                rows.append({"event": eid, "status": "PREDICTED", "p": round(pu, 4), "truth": y, "clean": clean})
                if clean:
                    ys.append(y); ps.append(pu); model_l.append((pu - y) ** 2); base_l.append((base - y) ** 2)
            else:
                rows.append({"event": eid, "status": rec[0]["status"] if rec else "MISSED", "truth": y, "clean": clean})
                if clean:
                    model_l.append(1.0); base_l.append((base - y) ** 2)
        n_clean = sum(1 for r in rows if r["clean"])
        pred = np.array([int(p > 0.5) for p in ps]); yy = np.array(ys)
        tp = ((pred == 1) & (yy == 1)).sum() if len(yy) else 0
        tn = ((pred == 0) & (yy == 0)).sum() if len(yy) else 0
        bal = None
        if len(yy) and (yy == 1).any() and (yy == 0).any():
            bal = float((tp / (yy == 1).sum() + tn / (yy == 0).sum()) / 2)
        mb, bb = (float(np.mean(model_l)) if model_l else None), (float(np.mean(base_l)) if base_l else None)
        return {"phase": S["phase"], "events_released": S["event"], "predictions_accepted": len(S["preds"]),
                "abstentions": sum(1 for r in rows if r["status"] == "ABSTAINED"),
                "missed": sum(1 for r in rows if r["status"] == "MISSED"),
                "evidence_items": len(S["evidence"]),
                "evidence_actions": sorted({v[0]["action"] for v in S["evidence"].values()}),
                "clean_events": n_clean, "coverage_on_clean": len(ys) / n_clean if n_clean else None,
                "accuracy": float((pred == yy).mean()) if len(yy) else None, "balanced_accuracy": bal,
                "brier_model": mb, "brier_baseline": bb,
                "skill_score_2x": (2 * min(max(1 - mb / bb, 0), 1)) if mb is not None and bb else None,
                "events": rows}
