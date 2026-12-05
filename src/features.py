"""Leakage-safe features: every feature at row t uses only bars with date <= t."""
import numpy as np
import pandas as pd

FEATURES = ["ret1", "ret2", "ret5", "ret10", "vol5", "vol20", "range1", "gap", "vol_z20", "ma_ratio10", "mom_dir5"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: validated bars sorted by date. Returns df + FEATURES (NaN during warm-up)."""
    d = df.copy()
    c = d["close"]
    r = np.log(c).diff()
    d["ret1"] = r
    d["ret2"] = np.log(c).diff(2)
    d["ret5"] = np.log(c).diff(5)
    d["ret10"] = np.log(c).diff(10)
    d["vol5"] = r.rolling(5).std()
    d["vol20"] = r.rolling(20).std()
    d["range1"] = (d["high"] - d["low"]) / c
    d["gap"] = np.log(d["open"] / c.shift(1))
    lv = np.log1p(d["volume"])
    d["vol_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    d["ma_ratio10"] = c / c.rolling(10).mean() - 1
    d["mom_dir5"] = (r > 0).rolling(5).mean()
    return d


def add_label(d: pd.DataFrame) -> pd.DataFrame:
    """label[t] = 1 iff close[t+1] > close[t] (ties DOWN). Last row has no label (NaN)."""
    d = d.copy()
    nxt = d["close"].shift(-1)
    d["label"] = (nxt > d["close"]).astype(float).where(nxt.notna())
    return d


def training_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = add_label(make_features(df))
    return d.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)
