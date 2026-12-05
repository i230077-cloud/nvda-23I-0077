"""End-to-end: drift alert -> automatic retraining -> quality gate -> promotion/rejection, via the agent."""
from src import lifecycle, metrics
from tests.mock_market import synthetic_bars


def actions(agent):
    return [(e["action"], e["outcome"]) for e in agent.ev.read_jsonl("agent_events.jsonl")]


def val(counter_child):
    return counter_child._value.get()


def test_drift_triggers_retrain_blocked_then_resumes_automatically(make_env):
    # model trained on calm data; replay history is short (250 bars) and already shifted (vol x4 from bar 100)
    calm = synthetic_bars(700, seed=1)
    shifted = synthetic_bars(500, seed=2, vol_scale_from=100, scale=4.0)
    agent, mk = make_env(calm, shifted, 250)
    blocked0 = val(metrics.RETRAIN_BLOCKED)
    agent.tick()  # warm-up
    mk.release(); agent.tick()
    a = actions(agent)
    assert ("DRIFT_CHECK", "DETECTED") in a and ("RETRAIN_REQUESTED", "TRIGGERED") in a
    assert ("TRAIN", "BLOCKED") in a and agent.state["retrain_pending"] is not None
    assert agent.status()["drift_detected"] is True and val(metrics.RETRAIN_BLOCKED) > blocked0
    done_before = [x for x in a if x[0] in ("PROMOTE", "REJECT")]
    assert not done_before
    # keep feeding events: once enough labeled rows exist the blocked retrain resumes by itself
    for _ in range(100):
        mk.release(); agent.tick()
        if agent.state["retrain_pending"] is None:
            break
    a = actions(agent)
    assert agent.state["retrain_pending"] is None
    assert ("TRAIN", "COMPLETED") in a and ("QUALITY_CHECK", "PASS") in a or ("QUALITY_CHECK", "FAIL") in a
    assert ("PROMOTE", "SERVING") in a or ("REJECT", "INCUMBENT_RETAINED") in a
    qc = [e for e in agent.ev.read_jsonl("agent_events.jsonl") if e["action"] == "QUALITY_CHECK"][-1]["details"]
    assert {"candidate_brier", "incumbent_brier", "baseline_brier", "criteria", "passed"} <= set(qc)
    # a trigger evidence id links the training outcome back to the alert
    trig = [e for e in agent.ev.read_jsonl("agent_events.jsonl") if e["action"] == "RETRAIN_REQUESTED"]
    assert qc["trigger_evidence_id"] in {t["evidence_id"] for t in trig}


def test_rejected_candidate_keeps_serving_model_and_predictions_continue(make_env):
    calm = synthetic_bars(700, seed=1)
    same_regime = synthetic_bars(900, seed=2)  # pure random walk, same regime: a retrained model cannot improve
    agent, mk = make_env(calm, same_regime, 450)
    agent.tick()
    # bias alert via degraded matured performance (30 forecasts with Brier 0.5)
    agent.state["matured"] = [{"as_of": "x", "p": 0.0, "y": 1, "brier": 0.5}] * 30
    v0 = agent.store.version
    rejected0 = val(metrics.RETRAINS.labels("rejected"))
    for _ in range(3):
        mk.release(); agent.tick()
    a = actions(agent)
    assert ("REJECT", "INCUMBENT_RETAINED") in a and ("PROMOTE", "SERVING") not in a
    assert val(metrics.RETRAINS.labels("rejected")) == rejected0 + 1
    assert agent.store.version == v0
    ps = agent.ev.read_jsonl("predictions.jsonl")
    assert all(p["payload"]["status"] == "PREDICTED" and p["payload"]["model_version"] == v0 for p in ps)
    assert all(p["payload"]["drift_detected"] for p in ps[:1])


def test_promoted_candidate_becomes_serving_model_in_next_prediction(make_env):
    calm = synthetic_bars(700, seed=1, momentum=0.0)
    new_regime = synthetic_bars(1000, seed=9, momentum=0.7, vol_scale_from=0, scale=4.0)  # shifted AND learnable
    agent, mk = make_env(calm, new_regime, 600)
    agent.tick()
    v0 = agent.store.version
    promoted0 = val(metrics.RETRAINS.labels("promoted"))
    mk.release(); agent.tick()
    mk.release(); agent.tick()
    a = actions(agent)
    assert ("PROMOTE", "SERVING") in a, a
    assert val(metrics.RETRAINS.labels("promoted")) == promoted0 + 1
    v1 = agent.store.version
    assert v1 != v0 and agent.store.manifest["previous"]["model_version"] == v0
    mk.release(); agent.tick()
    last = agent.ev.read_jsonl("predictions.jsonl")[-1]["payload"]
    assert last["model_version"] == v1 and last["trained_through"] <= last["as_of"]
    promo = [e for e in agent.ev.read_jsonl("agent_events.jsonl") if e["action"] == "PROMOTE"][-1]["details"]
    assert promo["old_version"] == v0 and promo["new_version"] == v1 and promo["serving"] is True
