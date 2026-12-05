import json
import os

import pandas as pd
import pytest

from src import drift, lifecycle, train
from tests.conftest import write_csv
from tests.mock_market import synthetic_bars


def df_of(bars):
    d = pd.DataFrame(bars)
    d["date"] = pd.to_datetime(d["date"])
    return d


def test_no_drift_on_same_distribution():
    ref = drift.reference_stats(df_of(synthetic_bars(800, seed=1)))
    alarms = 0
    for seed in range(2, 12):
        r = drift.check_drift(df_of(synthetic_bars(120, seed=seed)), ref, [])
        alarms += r["drifted"]
    assert alarms <= 1  # PSI threshold 0.25 keeps false alarms rare


def test_volatility_and_volume_shift_detected():
    ref = drift.reference_stats(df_of(synthetic_bars(800, seed=1)))
    shifted = synthetic_bars(120, seed=5, vol_scale_from=60, scale=4.0)
    r = drift.check_drift(df_of(shifted), ref, [])
    assert r["drifted"] and r["kind"] == "data" and r["statistic"] > drift.PSI_THRESHOLD and r["window"] == 60


def test_performance_drift_needs_enough_matured_labels():
    ref = drift.reference_stats(df_of(synthetic_bars(800, seed=1)))
    h = df_of(synthetic_bars(120, seed=2))
    assert not drift.check_drift(h, ref, [0.5] * (drift.MIN_MATURED - 1))["drifted"]
    r = drift.check_drift(h, ref, [0.5] * drift.MIN_MATURED)
    assert r["drifted"] and "performance" in r["kind"]
    assert not drift.check_drift(h, ref, [0.2] * 40)["drifted"]


def test_insufficient_window_is_not_drift():
    ref = drift.reference_stats(df_of(synthetic_bars(800, seed=1)))
    assert not drift.check_drift(df_of(synthetic_bars(20, seed=2)), ref, [])["drifted"]


def store_for(tmp_path, bars, name="m"):
    d = str(tmp_path / name)
    train.train_and_register(write_csv(tmp_path / f"{name}.csv", bars), "v-incumbent", d, families=["logreg"])
    return lifecycle.ModelStore(d)


def test_retrain_blocked_when_not_enough_labeled_rows(tmp_path):
    st = store_for(tmp_path, synthetic_bars(700, seed=1))
    r = lifecycle.attempt_retrain(st, df_of(synthetic_bars(200, seed=3)))
    assert r["outcome"] == "blocked" and r["details"]["required_rows"] == lifecycle.MIN_ROWS


def test_candidate_rejected_when_not_better_incumbent_retained(tmp_path):
    st = store_for(tmp_path, synthetic_bars(700, seed=1))
    before = st.manifest["model_sha256"]
    r = lifecycle.attempt_retrain(st, df_of(synthetic_bars(600, seed=4)))  # pure random walk: nothing to learn
    assert r["outcome"] == "rejected" and r["details"]["passed"] is False
    assert st.manifest["model_sha256"] == before and st.ready


def test_better_candidate_promoted_and_serving(tmp_path):
    st = store_for(tmp_path, synthetic_bars(700, seed=1, momentum=0.0))  # incumbent learned a random walk
    old = dict(st.manifest)
    r = lifecycle.attempt_retrain(st, df_of(synthetic_bars(900, seed=7, momentum=0.7)))  # regime changed
    d = r["details"]
    assert r["outcome"] == "promoted", d
    assert d["candidate_brier"] <= d["incumbent_brier"] - lifecycle.MIN_IMPROVE
    assert st.version == d["new_version"] != old["model_version"] and d["serving"] is True
    assert st.manifest["previous"]["model_sha256"] == old["model_sha256"]  # fallback preserved
    rec = [json.loads(x) for x in open(os.path.join(st.dir, "promotions.jsonl"))][-1]
    assert rec["old_version"] == old["model_version"] and rec["new_sha256"] == st.manifest["model_sha256"]
    assert lifecycle.ModelStore(st.dir).version == d["new_version"]  # reloadable from disk


def test_corrupt_new_model_falls_back_to_previous(tmp_path):
    st = store_for(tmp_path, synthetic_bars(700, seed=1))
    lifecycle.attempt_retrain(st, df_of(synthetic_bars(900, seed=7, momentum=0.7)))
    new = dict(st.manifest)
    assert new["previous"]
    with open(new["model_path"], "wb") as f:
        f.write(b"corrupted")
    reloaded = lifecycle.ModelStore(st.dir)
    assert reloaded.ready and reloaded.fallback_used and reloaded.version == new["previous"]["model_version"]


def test_promote_of_unloadable_model_reverts(tmp_path):
    st = store_for(tmp_path, synthetic_bars(700, seed=1))
    good = st.version
    bad = {**st.manifest, "model_version": "bad", "model_sha256": "0" * 64}
    with pytest.raises(ValueError):
        st.promote(bad)
    assert st.version == good and lifecycle.ModelStore(st.dir).version == good
