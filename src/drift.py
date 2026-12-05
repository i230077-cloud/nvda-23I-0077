"""Drift/bias detection. Thresholds are frozen here (justified in DECISIONS.md).

Data drift: Population Stability Index (PSI, 5 quantile bins fixed from the training data) of the
last WINDOW sessions for log-return, intraday range and log-volume; drift if >= MIN_FEATURES exceed
PSI_THRESHOLD (0.25 = conventional "significant shift"). Bias: mean Brier over the last BRIER_WINDOW
matured predictions above BRIER_THRESHOLD (0.30; a constant 0.5 forecast scores 0.25).
"""
import numpy as np
import pandas as pd

BINS = 5
WINDOW = 60
MIN_WINDOW = 30
PSI_THRESHOLD = 0.25
MIN_FEATURES = 2
BRIER_WINDOW = 30
MIN_MATURED = 20
BRIER_THRESHOLD = 0.30
COLS = ["ret1", "range1", "lvol"]


def drift_inputs(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"ret1": np.log(df["close"]).diff(), "range1": (df["high"] - df["low"]) / df["close"],
                        "lvol": np.log1p(df["volume"])})
    return out.dropna()


def reference_stats(df: pd.DataFrame) -> dict:
    x = drift_inputs(df)
    ref = {}
    for c in COLS:
        edges = np.quantile(x[c], np.linspace(0, 1, BINS + 1)[1:-1])
        props = np.bincount(np.searchsorted(edges, x[c].values, side="right"), minlength=BINS) / len(x)
        ref[c] = {"edges": edges.tolist(), "props": props.tolist()}
    return ref


def psi(values, edges, props) -> float:
    a = np.bincount(np.searchsorted(edges, values, side="right"), minlength=BINS) / len(values)
    a, e = np.clip(a, 1e-4, None), np.clip(props, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check_drift(hist: pd.DataFrame, reference: dict, matured_brier: list) -> dict:
    res = {"drifted": False, "kind": "none", "statistic": 0.0, "threshold": PSI_THRESHOLD, "window": 0,
           "psi": {}, "rolling_brier": None, "n_matured": len(matured_brier),
           "brier_threshold": BRIER_THRESHOLD, "min_features": MIN_FEATURES}
    w = drift_inputs(hist).tail(WINDOW) if reference else pd.DataFrame()
    res["window"] = len(w)
    kinds = []
    if reference and len(w) >= MIN_WINDOW:
        res["psi"] = {c: psi(w[c].values, reference[c]["edges"], reference[c]["props"]) for c in COLS}
        res["statistic"] = max(res["psi"].values())
        if sum(v > PSI_THRESHOLD for v in res["psi"].values()) >= MIN_FEATURES:
            kinds.append("data")
    if len(matured_brier) >= MIN_MATURED:
        res["rolling_brier"] = float(np.mean(matured_brier[-BRIER_WINDOW:]))
        if res["rolling_brier"] > BRIER_THRESHOLD:
            kinds.append("performance")
    if kinds:
        res["drifted"], res["kind"] = True, "+".join(kinds)
    return res
