"""Ingestion, validation and canonical hashing of daily OHLCV bars."""
import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]


@dataclass
class Validation:
    valid: pd.DataFrame
    issues: list = field(default_factory=list)  # (date_or_index, reason)

    @property
    def ok(self):
        return not self.issues


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _row_issue(r):
    try:
        date.fromisoformat(str(r["date"]))
    except ValueError:
        return "bad_date"
    o, h, l, c, v = (_num(r[k]) for k in ("open", "high", "low", "close", "volume"))
    if None in (o, h, l, c, v):
        return "non_finite_or_null"
    if min(o, h, l, c) <= 0:
        return "non_positive_price"
    if not (l <= min(o, c) and h >= max(o, c) and l <= h):
        return "ohlc_inconsistent"
    if v < 0 or v != int(v):
        return "bad_volume"
    return None


def validate_bars(bars) -> Validation:
    """Validate raw bars (list of dicts or DataFrame). Invalid and duplicate-date rows are
    reported in `issues` and excluded from `valid`; nothing is repaired or invented."""
    df = pd.DataFrame(bars)
    issues = []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return Validation(pd.DataFrame(columns=COLUMNS), [("schema", f"missing:{','.join(missing)}")])
    df = df[COLUMNS].copy()
    bad = df.apply(_row_issue, axis=1)
    for i in df.index[bad.notna()]:
        issues.append((str(df.at[i, "date"]), bad[i]))
    df = df[bad.isna()]
    dup = df["date"].astype(str).duplicated(keep=False)
    for d in df.loc[dup, "date"].astype(str).unique():
        issues.append((d, "duplicate_date"))
    df = df[~dup].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in COLUMNS[1:]:
        df[c] = pd.to_numeric(df[c])
    df["volume"] = df["volume"].astype("int64")
    df = df.sort_values("date").reset_index(drop=True)
    return Validation(df, issues)


def load_csv(path) -> Validation:
    return validate_bars(pd.read_csv(path))


def canonical_sha256(bars) -> str:
    """SHA-256 of the canonical JSON array specified by the assignment contract."""
    rows = sorted(bars, key=lambda b: b["date"])
    s = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_bars(df: pd.DataFrame) -> list:
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[COLUMNS].to_dict("records")
