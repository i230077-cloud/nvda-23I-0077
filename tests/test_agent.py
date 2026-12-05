import json
import re

import pytest

from src.agent import Agent
from src.config import Settings
from tests.mock_market import synthetic_bars

HEX = re.compile(r"^[0-9a-f]{64}$")


def lines(agent, name):
    return agent.ev.read_jsonl(name)


def run_event(agent, mk):
    mk.release()
    agent.tick()


def setup_open(make_env, bars, warmup=700):
    agent, mk = make_env(bars[:600], bars, warmup)
    agent.tick()  # WAITING -> warm-up
    return agent, mk


def test_prediction_contract(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    p = lines(agent, "predictions.jsonl")[0]
    pl = p["payload"]
    assert p["http_status"] == 201 and p["receipt"]["status"] == "ACCEPTED" and p["error"] is None
    assert pl["schema_version"] == "1.0" and pl["symbol"] == "NVDA" and pl["status"] == "PREDICTED"
    assert pl["roll_no"] == "23I-0077" and pl["event_id"] == "evt-0001" and pl["session_id"] == "demo-01"
    assert 0 <= pl["probability_up"] <= 1
    assert pl["direction"] == ("UP" if pl["probability_up"] > 0.5 else "DOWN")
    assert HEX.match(pl["model_sha256"]) and HEX.match(pl["data_sha256"])
    assert pl["trained_through"] <= pl["as_of"] and pl["target_date"] == walk[701]["date"]
    assert pl["as_of"] == walk[700]["date"] and isinstance(pl["drift_detected"], bool)
    assert set(pl) == {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                       "status", "direction", "probability_up", "model_version", "model_sha256",
                       "trained_through", "data_sha256", "drift_detected", "reason_code"}
    ev = lines(agent, "agent_events.jsonl")
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"} <= {e["action"] for e in ev}
    assert set(ev[0]) >= {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome",
                          "model_version", "details"}
    assert agent.status()["last_receipt_id"] == p["receipt"]["receipt_id"]


def test_data_sha_matches_raw_snapshot(make_env, walk):
    from src.data import canonical_sha256
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    snap = json.load(open(f"{agent.ev.path}/snapshots/evt-0001.json"))
    assert lines(agent, "predictions.jsonl")[0]["payload"]["data_sha256"] == canonical_sha256(snap["bars"])


def test_repeated_poll_is_not_a_new_event_and_restart_keeps_decision(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    agent.tick(); agent.tick()
    assert sum(1 for c in mk.calls if c == ("POST", "http://m/v1/predictions")) == 1
    first = lines(agent, "predictions.jsonl")[0]["payload"]
    # restart: new Agent object on the same evidence/model dirs, same market
    from src.client import MarketClient
    a2 = Agent(agent.s, client=MarketClient("http://m", "tok", session=mk), retrain_async=False)
    a2.tick()
    assert sum(1 for c in mk.calls if c == ("POST", "http://m/v1/predictions")) == 1
    assert a2.state["events"]["evt-0001"]["payload"] == first


def test_restart_after_failed_send_resends_identical_payload(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    mk.deadline = None
    mk.fail_next = [503, 503, 503]  # no deadline -> 3 attempts then give up, no receipt
    run_event(agent, mk)
    assert not agent.state["events"]["evt-0001"]["receipt"]
    from src.client import MarketClient
    a2 = Agent(agent.s, client=MarketClient("http://m", "tok", session=mk), retrain_async=False)
    a2.tick()
    ps = [p for p in lines(a2, "predictions.jsonl")]
    assert ps[-1]["http_status"] == 201
    assert all(p["payload"] == ps[0]["payload"] for p in ps)  # never a new forecast


def test_transient_errors_retried_and_failures_counted(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    mk.fail_next = [503, 429]
    run_event(agent, mk)
    ps = lines(agent, "predictions.jsonl")
    assert [p["http_status"] for p in ps] == [503, 429, 201] and [p["attempt_no"] for p in ps] == [1, 2, 3]


def test_conflict_is_not_blindly_retried(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    mk.fail_next = [409]
    run_event(agent, mk)
    ps = lines(agent, "predictions.jsonl")
    assert len(ps) == 1 and ps[0]["http_status"] == 409 and ps[0]["receipt"] is None
    assert not agent.state["events"]["evt-0001"]["receipt"]


@pytest.mark.parametrize("name,mut", [
    ("null_close", lambda b: b[:-1] + [{**b[-1], "close": None}]),
    ("negative_volume", lambda b: b[:-1] + [{**b[-1], "volume": -1}]),
    ("bad_ohlc", lambda b: b[:-1] + [{**b[-1], "high": 0.01}]),
])
def test_invalid_latest_bar_abstains_invalid_data(make_env, walk, name, mut):
    agent, mk = setup_open(make_env, walk)
    mk.corrupt = mut
    run_event(agent, mk)
    pl = lines(agent, "predictions.jsonl")[0]["payload"]
    assert pl["status"] == "ABSTAINED" and pl["reason_code"] == "INVALID_DATA"
    assert pl["direction"] is None and pl["probability_up"] is None
    assert any(e["action"] == "VALIDATE" and e["outcome"] == "FAILED" for e in lines(agent, "agent_events.jsonl"))


def test_duplicate_date_in_latest_abstains_and_old_bad_row_is_ignored(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    mk.corrupt = lambda b: b + [dict(b[-1])]  # duplicate latest date
    run_event(agent, mk)
    assert lines(agent, "predictions.jsonl")[0]["payload"]["reason_code"] == "INVALID_DATA"
    mk.corrupt = lambda b: [{**b[0], "close": None}] + b[1:]  # malformed old row only
    run_event(agent, mk)
    assert lines(agent, "predictions.jsonl")[-1]["payload"]["status"] == "PREDICTED"


def test_repaired_bar_replaces_earlier_value(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    d, orig_high = walk[700]["date"], walk[700]["high"]
    assert agent.state["history"][d]["close"] == walk[700]["close"]
    mk.full[700] = {**walk[700], "high": walk[700]["high"] + 1}  # snapshot authoritative
    run_event(agent, mk)
    assert agent.state["history"][d]["high"] == orig_high + 1


def test_missing_credentials_rejected_in_replay():
    with pytest.raises(ValueError, match="MARKET_API_TOKEN"):
        Settings(data_mode="replay", market_api_url="http://x", session_id="s").validate()
    Settings(data_mode="offline").validate()  # offline needs no central credentials


def test_central_evidence_delivered_with_receipts_and_idempotent(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    n = len(lines(agent, "agent_events.jsonl"))
    for _ in range(4):
        agent.tick()
    rc = lines(agent, "agent_receipts.jsonl")
    assert len(mk.evidence) >= 1 and all(r["receipt"] for r in rc)
    sent = {r["payload"]["evidence_id"] for r in rc}
    assert any(r["payload"]["action"] == "DRIFT_CHECK" for r in rc)
    assert all(r["payload"]["schema_version"] == "1.0" and len(r["payload"]["evidence_id"]) <= 128 for r in rc)
    assert len(sent) == len(rc)  # each evidence delivered once


def test_session_phases_closed_and_finished(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    mk.phase = "CLOSED"; agent.tick()
    assert agent.status()["state"] == "closed"
    mk.finish(); agent.tick()
    assert agent.status()["state"] == "finished"
    assert sum(1 for c in mk.calls if c == ("POST", "http://m/v1/predictions")) == 1


def test_labels_mature_only_after_target_bar_visible(make_env, walk):
    agent, mk = setup_open(make_env, walk)
    run_event(agent, mk)
    assert agent.state["matured"] == []           # target bar not yet visible
    run_event(agent, mk)
    assert len(agent.state["matured"]) == 1       # first forecast now resolved
    m = agent.state["matured"][0]
    assert m["y"] == int(walk[701]["close"] > walk[700]["close"])
