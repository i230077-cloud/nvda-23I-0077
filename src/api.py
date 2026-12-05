"""Student-hosted REST API (port 8000): health, readiness, latest prediction, metrics, agent status."""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import Settings


def create_app(agent=None, start_background=True):
    holder = {"agent": agent}

    @asynccontextmanager
    async def lifespan(app):
        if holder["agent"] is None:
            holder["agent"] = Agent(Settings.from_env())
        a = holder["agent"]
        if start_background:
            def run():
                try:
                    a.bootstrap()
                    if a.s.data_mode == "replay":
                        a.run_forever()
                except Exception as e:  # keep API alive and visible
                    a.status_state = "error"
                    a.emit(None, "ERROR", "AGENT_CRASH", {"error": repr(e)})
            threading.Thread(target=run, daemon=True).start()
        yield

    app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)

    def ag():
        return holder["agent"]

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": ag().s.roll_no}

    @app.get("/ready")
    def ready(response: Response):
        a = ag()
        ok = a.store.ready
        response.status_code = 200 if ok else 503
        return {"ready": ok, "model_version": a.store.version}

    @app.get("/prediction/latest")
    def latest():
        env = ag().state["last_envelope"]
        if env is None:
            raise HTTPException(404, "no prediction attempted yet")
        return env

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        return ag().status()

    return app


def app_factory():
    return create_app()
