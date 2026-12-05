"""The mock instructor API must itself follow the contract, otherwise rehearsals prove nothing."""
import importlib
import os

import pytest
from fastapi.testclient import TestClient

H = {"Authorization": "Bearer demo-token"}


@pytest.fixture
def mm(monkeypatch):
    monkeypatch.setenv("MOCK_AUTO", "0")
    monkeypatch.setenv("MOCK_CSV", "data/nvda.csv")
    monkeypatch.setenv("MOCK_EVENTS", "6")
    monkeypatch.setenv("MOCK_CORRUPT_EVENTS", "2")
    monkeypatch.setenv("MOCK_WINDOW", "300")
    from mock_market import server
    importlib.reload(server)
    return server, TestClient(server.app)


def payload(sess, **kw):
    p = {"schema_version": "1.0", "roll_no": "23I-0077", "session_id": "demo-01", "event_id": sess["event_id"],
         "symbol": "NVDA", "as_of": sess["as_of"], "target_date": sess["next_session"], "status": "PREDICTED",
         "direction": "UP", "probability_up": 0.6, "model_version": "m1", "model_sha256": "a" * 64,
         "trained_through": "2018-02-07", "data_sha256": "b" * 64, "drift_detected": False, "reason_code": "OK"}
    p.update(kw)
    return p


def test_auth_required_and_waiting_phase(mm):
    s, c = mm
    assert c.get("/v1/session").status_code == 401
    assert c.post("/v1/predictions", json={}).status_code == 401
    j = c.get("/v1/session", headers=H).json()
    assert j["phase"] == "WAITING" and j["event_id"] is None and j["as_of"] is None and j["poll_seconds"]
    b = c.get("/v1/bars?limit=750", headers=H).json()
    assert b["event_id"] is None and len(b["bars"]) == 750


def test_release_exposes_next_bar_and_corrupts_only_that_snapshot(mm):
    s, c = mm
    s.release()
    j1 = c.get("/v1/session", headers=H).json()
    assert j1["phase"] == "OPEN" and j1["event_id"] == "evt-0001" and j1["next_session"] > j1["as_of"]
    b1 = c.get("/v1/bars?limit=750", headers=H).json()
    assert (b1["as_of"], b1["event_id"]) == (j1["as_of"], "evt-0001") and b1["bars"][-1]["date"] == j1["as_of"]
    s.release()  # event 2 is configured as malformed
    assert c.get("/v1/bars?limit=750", headers=H).json()["bars"][-1]["close"] is None
    s.release()  # event 3: repaired in the next snapshot
    assert c.get("/v1/bars?limit=750", headers=H).json()["bars"][-2]["close"] is not None


def test_prediction_idempotence_conflict_validation_and_stale(mm):
    s, c = mm
    s.release()
    sess = c.get("/v1/session", headers=H).json()
    p = payload(sess)
    r = c.post("/v1/predictions", json=p, headers=H)
    assert r.status_code == 201 and r.json()["status"] == "ACCEPTED"
    r2 = c.post("/v1/predictions", json=p, headers=H)
    assert r2.status_code == 200 and r2.json() == r.json()
    assert c.post("/v1/predictions", json=payload(sess, probability_up=0.4, direction="DOWN"), headers=H).status_code == 409
    s.release()
    assert c.post("/v1/predictions", json=p, headers=H).status_code == 200  # identical retry still returns the receipt
    sess2 = c.get("/v1/session", headers=H).json()
    bad = [payload(sess2, direction="DOWN"),                         # direction inconsistent with probability
           payload(sess2, probability_up=1.5),                       # outside [0,1]
           payload(sess2, model_sha256="xyz"),                       # not a sha256
           payload(sess2, trained_through="2099-01-01"),             # trained after as_of
           payload(sess2, status="ABSTAINED")]                       # abstention must have null fields
    for b in bad:
        assert c.post("/v1/predictions", json=b, headers=H).status_code == 422, b
    assert c.post("/v1/predictions", json=payload(sess2, roll_no="X"), headers=H).status_code == 403
    stale = payload(sess2, event_id="evt-0001")
    assert c.post("/v1/predictions", json={**stale, "probability_up": 0.7}, headers=H).status_code == 409
    ab = payload(sess2, status="ABSTAINED", direction=None, probability_up=None, reason_code="INVALID_DATA")
    assert c.post("/v1/predictions", json=ab, headers=H).status_code == 201


def test_agent_events_contract(mm):
    s, c = mm
    e = {"schema_version": "1.0", "roll_no": "23I-0077", "session_id": "demo-01", "event_id": None, "evidence_id": "e1",
         "timestamp_utc": "2026-12-05T10:00:15Z", "action": "DRIFT_CHECK", "outcome": "DETECTED", "model_version": None,
         "details": {"statistic": 0.31, "threshold": 0.2}}
    assert c.post("/v1/agent-events", json=e, headers=H).status_code == 201
    assert c.post("/v1/agent-events", json=e, headers=H).status_code == 200
    assert c.post("/v1/agent-events", json={**e, "outcome": "CLEAR"}, headers=H).status_code == 409
    assert c.post("/v1/agent-events", json={**e, "evidence_id": "e2", "action": "NOPE"}, headers=H).status_code == 422
    assert c.post("/v1/agent-events", json={**e, "evidence_id": "e3", "timestamp_utc": "yesterday"}, headers=H).status_code == 422
    assert c.post("/v1/agent-events", json={**e, "evidence_id": "e4", "roll_no": "X"}, headers=H).status_code == 403
    assert c.post("/v1/agent-events", json={**e, "evidence_id": "x" * 129}, headers=H).status_code == 422
    big = {**e, "evidence_id": "e5", "details": {"blob": "x" * 70000}}
    assert c.post("/v1/agent-events", json=big, headers=H).status_code == 413


def test_summary_scores_abstentions_as_loss_one(mm):
    s, c = mm
    s.release()
    sess = c.get("/v1/session", headers=H).json()
    c.post("/v1/predictions", json=payload(sess, probability_up=0.9), headers=H)
    sm = c.get("/_control/summary").json()
    assert sm["predictions_accepted"] == 1 and sm["events_released"] == 1 and sm["coverage_on_clean"] == 1.0
