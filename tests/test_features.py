import numpy as np
import pandas as pd
from src.data import load_csv
from src.features import FEATURES, add_label, make_features, training_frame


def bars():
    return load_csv("data/nvda.csv").valid


def test_features_do_not_use_future_rows():
    df = bars()
    full = make_features(df)
    t = 600
    trunc = make_features(df.iloc[: t + 1])
    # features at t computed from rows <= t must equal features computed with the whole series
    pd.testing.assert_series_equal(full.loc[t, FEATURES], trunc.loc[t, FEATURES], check_names=False)
    # and changing the future must not change features at t
    mod = df.copy()
    mod.loc[t + 1 :, ["open", "high", "low", "close"]] *= 3
    pd.testing.assert_series_equal(make_features(mod).loc[t, FEATURES], full.loc[t, FEATURES], check_names=False)


def test_label_is_next_close_higher_ties_down_and_last_row_unlabeled():
    df = pd.DataFrame({"date": pd.date_range("2025-03-06", periods=4, freq="B"),
                       "open": 1.0, "high": 2.0, "low": 0.5, "volume": 1,
                       "close": [123.0, 125.0, 121.0, 121.0]})
    lab = add_label(df)["label"].tolist()
    assert lab[:3] == [1.0, 0.0, 0.0]  # up, down, tie->down
    assert np.isnan(lab[3])


def test_training_frame_has_no_nan_and_drops_final_unlabeled_row():
    df = bars()
    tf = training_frame(df)
    assert not tf[FEATURES + ["label"]].isna().any().any()
    assert tf["date"].iloc[-1] < df["date"].iloc[-1]


def test_walk_forward_train_dates_precede_test_dates(tmp_path, monkeypatch):
    from src import train
    monkeypatch.setattr(train, "MLFLOW_URI", f"sqlite:///{tmp_path/'m.db'}")
    m = train.train_and_register("data/nvda.csv", "test", model_dir=str(tmp_path))
    assert m["trained_through"] <= "2018-02-07"
    assert len(m["model_sha256"]) == 64 and 0 <= m["validation"]["brier"] <= 1
