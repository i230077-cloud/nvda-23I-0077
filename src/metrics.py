from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Snapshots with invalid rows")
DRIFT = Gauge("nvda_drift_detected", "1 if drift/bias currently detected")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining attempts", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling",
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed submission attempts")
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrains blocked by insufficient labeled data")
PSI = Gauge("nvda_drift_psi", "Population stability index of recent window", ["feature"])
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Brier score over recent matured predictions")
MATURED = Gauge("nvda_matured_labels", "Matured prediction outcomes seen")
EVENTS = Counter("nvda_events_processed_total", "Replay events processed")
MODEL_INFO = Gauge("nvda_model_info", "Currently serving model", ["version"])
LAST_PROB = Gauge("nvda_last_probability_up", "Most recent probability_up")
NOTIFICATIONS = Counter("nvda_notifications_total", "Customer webhook notifications", ["outcome"])
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed central evidence deliveries")

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(s)
for o in ("delivered", "failed"):
    NOTIFICATIONS.labels(o)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(o)
DRIFT.set(0)
