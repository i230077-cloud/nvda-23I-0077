import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.config import Settings
from src.agent import Agent
from tests.conftest import write_csv
from tests.mock_market import synthetic_bars
from src import train


@pytest.fixture
def offline_agent(tmp_path):
    csv = write_csv(tmp_path / "nvda.csv", synthetic_bars(700, seed=1))
    st = Settings(roll_no="23I-0077", data_mode="offline", dataset_path=csv, evidence_path=str(tmp_path / "ev"),
                  model_dir=str(tmp_path / "m"))
    return Agent(st), st


def test_endpoints_before_and_after_model(offline_agent, monkeypatch):
    agent, st = offline_agent
    c = TestClient(create_app(agent, start_background=False))
    assert c.get("/health").json() == {"status": "ok", "roll_no": "23I-0077"}
    r = c.get("/ready")
    assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
    assert c.get("/prediction/latest").status_code == 404
    s = c.get("/agent/status").json()
    assert set(s) == {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                      "last_receipt_id"} and s["last_event_id"] is None
    assert "nvda_drift_detected" in c.get("/metrics").text  # useful before first event
    agent.bootstrap()  # offline: trains from the CSV (no central contact) and scores the last bar
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["model_version"] == agent.store.version
    p = c.get("/prediction/latest").json()
    assert p["status"] == "PREDICTED" and p["event_id"] is None
    assert agent.client is None  # offline never builds a central client
    m = c.get("/metrics").text
    for name in ("nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                 "nvda_model_retrains_total", "nvda_prediction_latency_seconds_bucket",
                 "nvda_submission_failures_total"):
        assert name in m
    assert 'nvda_predictions_total{status="PREDICTED"}' in m and 'nvda_predictions_total{status="ABSTAINED"}' in m


def test_model_reloads_from_disk_after_restart(offline_agent):
    agent, st = offline_agent
    agent.bootstrap()
    v = agent.store.version
    again = Agent(st)  # fresh process, same volumes
    assert again.store.ready and again.store.version == v


def test_webhook_subscription_and_delivery(offline_agent):
    from src.notify import Notifier
    agent, st = offline_agent
    sent = []

    class R:
        status_code = 200
    agent.notifier = Notifier(st.evidence_path, post=lambda url, **kw: sent.append((url, kw["json"])) or R(),
                              allow_private=False)
    c = TestClient(create_app(agent, start_background=False))
    assert c.get("/").status_code == 200 and "Get notified" not in c.get("/").text
    for bad in ("ftp://x.com/h", "http://127.0.0.1:9/h", "http://169.254.169.254/x", "notaurl"):
        assert c.post("/subscribe", json={"url": bad}).status_code == 400
    agent.notifier.allow_private = True
    assert c.post("/subscribe", json={"url": "http://hook.test/h"}).json()["subscribers"] == 1
    agent.notifier.publish({"status": "PREDICTED"}, wait=True)
    assert sent[-1] == ("http://hook.test/h", {"event": "prediction", "data": {"status": "PREDICTED"}})
    assert c.request("DELETE", "/subscribe", json={"url": "http://hook.test/h"}).json() == {"unsubscribed": True}
    n = len(sent)
    agent.notifier.publish({"status": "PREDICTED"}, wait=True)
    assert len(sent) == n
