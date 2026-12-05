"""Generates monitoring/grafana/dashboards/nvda.json (run: python scripts/gen_dashboard.py)."""
import json


def panel(i, title, exprs, x, y, w=8, h=8, kind="timeseries", unit=None):
    p = {"id": i, "title": title, "type": kind, "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "datasource": {"type": "prometheus", "uid": "prom"},
         "targets": [{"expr": e, "legendFormat": l, "refId": chr(65 + k)} for k, (e, l) in enumerate(exprs)]}
    if unit:
        p["fieldConfig"] = {"defaults": {"unit": unit}, "overrides": []}
    return p


LAT = "sum by (le) (rate(nvda_prediction_latency_seconds_bucket[5m]))"
PANELS = [
    panel(1, "Data quality: validation failures", [("increase(nvda_data_validation_failures_total[5m])", "failures/5m")], 0, 0),
    panel(2, "Drift detected (0/1)", [("nvda_drift_detected", "drift")], 8, 0, kind="stat"),
    panel(3, "Drift PSI per feature (threshold 0.25)", [("nvda_drift_psi", "{{feature}}")], 16, 0),
    panel(4, "Predictions accepted", [("sum by (status) (nvda_predictions_total)", "{{status}}")], 0, 8),
    panel(5, "Submission failures", [("increase(nvda_submission_failures_total[5m])", "failures/5m")], 8, 8),
    panel(6, "Prediction latency p95 / p50",
          [(f"histogram_quantile(0.95, {LAT})", "p95"), (f"histogram_quantile(0.5, {LAT})", "p50")], 16, 8, unit="s"),
    panel(7, "Model lifecycle: retrains by outcome",
          [("sum by (outcome) (nvda_model_retrains_total)", "{{outcome}}"), ("nvda_retrain_blocked_total", "blocked")], 0, 16),
    panel(8, "Serving model version", [("nvda_model_info == 1", "{{version}}")], 8, 16, kind="table"),
    panel(9, "Rolling Brier (matured) and matured labels",
          [("nvda_rolling_brier", "brier"), ("nvda_matured_labels", "matured")], 16, 16),
]
DASH = {"uid": "nvda-ops", "title": "NVDA Market Intelligence - Operations", "schemaVersion": 39, "version": 1,
        "refresh": "10s", "time": {"from": "now-1h", "to": "now"}, "panels": PANELS}

if __name__ == "__main__":
    with open("monitoring/grafana/dashboards/nvda.json", "w") as f:
        json.dump(DASH, f, indent=1)
