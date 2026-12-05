"""Walk-forward model selection, MLflow-tracked training and model manifest."""
import json
import os
import sys
import time
import uuid

import joblib
import mlflow
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import canonical_sha256, file_sha256, load_csv, to_bars
from .drift import reference_stats
from .features import FEATURES, training_frame

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MIN_TRAIN = 250


def candidates():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
        "hgb": lambda: CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, random_state=0),
            method="sigmoid", cv=3),
    }


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    return {"brier": brier_score_loss(y, p), "logloss": log_loss(y, p, labels=[0, 1]),
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred)}


def walk_forward(frame, make_model, n_splits=5):
    """Expanding-window past-only evaluation on the last ~40% of data. Returns (metrics, baseline_metrics)."""
    n = len(frame)
    start = int(n * 0.6)
    edges = np.linspace(start, n, n_splits + 1, dtype=int)
    ys, ps, bs = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        tr, te = frame.iloc[:a], frame.iloc[a:b]
        # labels in tr only use closes up to tr's last date + 1 row, all < te start
        m = make_model().fit(tr[FEATURES], tr["label"])
        ps.append(m.predict_proba(te[FEATURES])[:, 1])
        bs.append(np.full(len(te), np.clip(tr["label"].tail(60).mean(), 0.05, 0.95)))
        ys.append(te["label"].values)
    y, p, b = map(np.concatenate, (ys, ps, bs))
    return metrics(y, p), metrics(y, b)


def log_run(name, params, metrics_, artifact=None):
    """Log one MLflow run; returns run_id (None if tracking is unreachable)."""
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics_)
            if artifact:
                mlflow.log_artifact(artifact)
            return run.info.run_id
    except Exception as e:  # tracking outage must not stop serving
        print(f"mlflow logging failed: {e}", file=sys.stderr)
        return None


def fit_and_save(frame, df, family, val_metrics, base_metrics, data_version, data_sha256, model_dir):
    """Fit `family` on all labeled rows, persist the artifact and return its manifest."""
    model = candidates()[family]().fit(frame[FEATURES], frame["label"])
    # the last training label uses the next row's close, so the cutoff is that next date
    idx = df.index[df["date"] == frame["date"].iloc[-1]][0]
    trained_through = str(df["date"].iloc[min(idx + 1, len(df) - 1)].date())
    version = f"nvda-{time.strftime('%Y%m%d%H%M%S')}-{family}-{uuid.uuid4().hex[:6]}"
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, f"{version}.joblib")
    joblib.dump(model, path)
    run_id = log_run(f"final-{version}", {"model": family, "data_version": data_version,
                                         "trained_through": trained_through, "model_version": version,
                                         "data_sha256": data_sha256},
                     {f"wf_{k}": x for k, x in val_metrics.items()}, path)
    return {"model_version": version, "model_path": path, "model_sha256": file_sha256(path),
            "trained_through": trained_through, "dataset_sha256": data_sha256, "data_version": data_version,
            "mlflow_run_id": run_id, "family": family, "validation": val_metrics, "baseline": base_metrics,
            "reference": reference_stats(df)}


def write_manifest(manifest, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    tmp = os.path.join(model_dir, "manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, os.path.join(model_dir, "manifest.json"))


def train_and_register(csv_path, data_version="unversioned", model_dir=MODEL_DIR, cutoff_date=None, families=None):
    """Train all candidates, pick best by walk-forward Brier, fit on all data, save + log to MLflow."""
    v = load_csv(csv_path)
    df = v.valid if cutoff_date is None else v.valid[v.valid["date"] <= cutoff_date].reset_index(drop=True)
    frame = training_frame(df)
    if len(frame) < MIN_TRAIN * 2:
        raise ValueError("insufficient labeled rows")
    results = {}
    for name, mk in candidates().items():
        if families and name not in families:
            continue
        m, base = walk_forward(frame, mk)
        results[name] = (m, base)
        log_run(name, {"model": name, "features": ",".join(FEATURES), "data_version": data_version,
                       "n_rows": len(frame), "eval": "expanding walk-forward 5 folds on last 40%"},
                {**{f"wf_{k}": x for k, x in m.items()}, **{f"baseline_{k}": x for k, x in base.items()}})
    best = min(results, key=lambda k: results[k][0]["brier"])
    manifest = fit_and_save(frame, df, best, results[best][0], results[best][1], data_version,
                            canonical_sha256(to_bars(df)), model_dir)
    write_manifest(manifest, model_dir)
    return manifest


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DATASET_PATH", "data/nvda.csv")
    print(json.dumps({k: v for k, v in train_and_register(csv, os.environ.get("DATA_VERSION", "dev")).items()
                      if k != "reference"}, indent=2))
