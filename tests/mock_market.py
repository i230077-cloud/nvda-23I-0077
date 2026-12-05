"""In-process mock of the instructor market API contract, usable as MarketClient's HTTP session."""
import hashlib
from types import SimpleNamespace

import pandas as pd


def resp(status, body=None, headers=None):
    return SimpleNamespace(status_code=status, content=b"x" if body is not None else b"", headers=headers or {},
                           json=lambda: body)


class FakeMarket:
    def __init__(self, full_bars, warmup, token="tok", session_id="demo-01"):
        self.full, self.token, self.sid = full_bars, token, session_id
        self.i = warmup - 1          # index of last visible bar
        self.phase, self.n_event = "WAITING", 0
        self.preds, self.evidence = {}, {}
        self.fail_next = []          # statuses to return (once each) for POST /v1/predictions
        self.corrupt = None          # fn(bars)->bars applied to the visible snapshot
        self.deadline = "2099-01-01T00:00:00Z"
        self.calls = []

    def release(self):
        self.i += 1
        self.n_event += 1
        self.phase = "OPEN"

    def finish(self):
        self.phase = "FINISHED"

    def _auth(self, headers):
        return headers.get("Authorization") == f"Bearer {self.token}"

    def _event(self):
        return f"evt-{self.n_event:04d}" if self.phase == "OPEN" else None

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(("GET", url))
        if not self._auth(headers):
            return resp(401, {"error_code": "UNAUTHORIZED", "message": "bad token"})
        if url.endswith("/v1/session"):
            open_ = self.phase == "OPEN"
            nxt = self.full[self.i + 1]["date"] if open_ and self.i + 1 < len(self.full) else None
            return resp(200, {"session_id": self.sid, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                              "as_of": self.full[self.i]["date"] if self.phase != "WAITING" else None,
                              "next_session": nxt, "event_id": self._event(),
                              "deadline_utc": self.deadline if open_ else None, "poll_seconds": 5,
                              "evidence_deadline_utc": None})
        bars = [dict(b) for b in self.full[max(0, self.i - int(params["limit"]) + 1): self.i + 1]]
        if self.corrupt and self.phase == "OPEN":
            bars = self.corrupt(bars)
        return resp(200, {"session_id": self.sid, "event_id": self._event(),
                          "as_of": self.full[self.i]["date"] if self.phase != "WAITING" else None, "bars": bars})

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append(("POST", url))
        if not self._auth(headers):
            return resp(401, {"error_code": "UNAUTHORIZED", "message": "bad token"})
        if url.endswith("/v1/predictions"):
            if self.fail_next:
                st = self.fail_next.pop(0)
                return resp(st, {"error_code": "X", "message": "injected"}, {"Retry-After": "0"})
            key, store = json["event_id"], self.preds
        else:
            key, store = json["evidence_id"], self.evidence
        if key in store:
            old, rec = store[key]
            return resp(200, rec) if old == json else resp(409, {"error_code": "CONFLICT", "message": "dup"})
        rec = {"receipt_id": hashlib.md5(key.encode()).hexdigest(), "accepted_at": "2026-12-05T10:00:12Z",
               "status": "ACCEPTED"}
        store[key] = (json, rec)
        return resp(201, rec)


def synthetic_bars(n, seed=0, start="2015-01-01", momentum=0.0, vol=0.02, vol_scale_from=None, scale=1.0):
    """Random-walk OHLCV; `momentum` makes next-day direction partly predictable; volatility/volume can shift."""
    import numpy as np
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    price, prev, rows = 100.0, 0.0, []
    for k, d in enumerate(dates):
        s = scale if (vol_scale_from is not None and k >= vol_scale_from) else 1.0
        r = momentum * prev + rng.normal(0, vol * s)
        prev = r
        o = price
        c = price * (1 + r)
        h, l = max(o, c) * (1 + abs(rng.normal(0, 0.003 * s))), min(o, c) * (1 - abs(rng.normal(0, 0.003 * s)))
        rows.append({"date": d.strftime("%Y-%m-%d"), "open": round(o, 4), "high": round(h, 4), "low": round(l, 4),
                     "close": round(c, 4), "volume": int(rng.integers(8e6, 1.2e7) * s)})
        price = c
    return rows
