"""Student-hosted REST API (port 8000): health, readiness, latest prediction, metrics, agent status."""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import Settings


PAGE = '''<!doctype html><meta charset=utf-8><title>NVDA predictions</title>
<body style="font-family:system-ui;max-width:40rem;margin:3rem auto">
<h1>NVDA Market Intelligence</h1><p>Latest prediction: <code id=p>loading...</code></p>
<button id=b>Get notified</button>
<dialog id=d><form method=dialog><h3>Get each prediction by webhook</h3>
<p>Enter a public http(s) URL. We POST every prediction to it as JSON.</p>
<input id=u type=url placeholder="https://example.com/hook" size=40 required>
<p id=m></p><button value=ok id=s>Subscribe</button> <button id=x type=button>Unsubscribe</button> <button value=c>Close</button>
</form></dialog><script>
const $=i=>document.getElementById(i);
fetch('/prediction/latest').then(r=>r.json()).then(j=>$('p').textContent=j.status+' '+(j.direction||'')+' p(up)='+(j.probability_up??'-')).catch(()=>$('p').textContent='none yet');
$('b').onclick=()=>$('d').showModal();
async function call(method){const r=await fetch('/subscribe',{method,headers:{'content-type':'application/json'},body:JSON.stringify({url:$('u').value})});
const j=await r.json();$('m').textContent=r.ok?(method=='POST'?'Subscribed. A test notification was sent.':'Unsubscribed.'):(j.detail||'failed');}
$('s').onclick=e=>{e.preventDefault();call('POST')};$('x').onclick=()=>call('DELETE');
</script>'''


class Hook(BaseModel):
    url: str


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

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.post("/subscribe")
    def subscribe(h: Hook):
        n = ag().notifier
        try:
            n.subscribe(h.url)
        except ValueError as e:
            raise HTTPException(400, str(e))
        env = ag().state["last_envelope"]
        if env:  # test delivery so the customer sees it work immediately
            n.publish(env, event="subscribed", urls=[h.url])
        return {"subscribed": True, "subscribers": len(n.urls)}

    @app.delete("/subscribe")
    def unsubscribe(h: Hook):
        return {"unsubscribed": ag().notifier.unsubscribe(h.url)}

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        return ag().status()

    return app


def app_factory():
    return create_app()
