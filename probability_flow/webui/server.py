"""FastAPI app for building and exploring an argument network in the browser.

The server owns one `GraphSession` (the graph being edited) and exposes a small
JSON API over it; the static front end in `static/` renders the graph as SVG and
plays the layout animations the API returns. Run it with:

    python -m probability_flow.webui          # opens http://127.0.0.1:8000

Install the extra first: ``pip install 'probability-flow[webui]'`` (FastAPI +
uvicorn). State is a single in-process session — this is a local exploration
tool, not a multi-user service.
"""
# NB: no `from __future__ import annotations` here — FastAPI resolves the `Request`
# parameter annotation at request time, and it is imported inside create_app (to keep
# FastAPI an optional dependency), so the annotation must evaluate eagerly at def time.
from pathlib import Path

from .session import GraphSession

_STATIC = Path(__file__).parent / "static"


def create_app():
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "the web UI needs FastAPI and uvicorn, an optional extra. Install with: "
            "pip install 'probability-flow[webui]'"
        ) from exc

    app = FastAPI(title="probability-flow web UI")
    session = GraphSession()
    app.state.session = session

    @app.get("/")
    def index():
        return FileResponse(_STATIC / "index.html")

    @app.get("/api/state")
    def get_state():
        return session.state()

    @app.get("/api/node/{node_id}")
    def get_node(node_id: int):
        try:
            return session.node_detail(node_id)
        except KeyError:
            raise HTTPException(404, f"no node {node_id}")

    @app.post("/api/add")
    async def add(req: Request):
        body = await req.json()
        try:
            frames = session.add_premise(
                target_id=int(body["target_id"]),
                name=str(body.get("name", "")).strip(),
                kind=str(body.get("kind", "support")),
                lr=(None if body.get("lr") in (None, "") else float(body["lr"])),
                prior=float(body.get("prior", 0.5)),
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        return {"state": session.state(), "frames": frames}

    @app.post("/api/add_effect")
    async def add_effect(req: Request):
        body = await req.json()
        try:
            frames = session.add_effect(
                source_id=int(body["source_id"]),
                name=str(body.get("name", "")).strip(),
                kind=str(body.get("kind", "support")),
                lr=(None if body.get("lr") in (None, "") else float(body["lr"])),
                prior=float(body.get("prior", 0.5)),
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        return {"state": session.state(), "frames": frames}

    @app.post("/api/lr")
    async def set_lr(req: Request):
        body = await req.json()
        session.set_lr(int(body["target_id"]), int(body["src_id"]),
                       None if body.get("lr") in (None, "") else float(body["lr"]))
        return {"state": session.state()}

    @app.post("/api/evidence")
    async def evidence(req: Request):
        body = await req.json()
        val = body.get("value")
        session.set_evidence(int(body["node_id"]),
                             None if val in (None, "") else int(val))
        return {"state": session.state()}

    @app.post("/api/prior")
    async def prior(req: Request):
        body = await req.json()
        session.set_prior(int(body["node_id"]), float(body["prior"]))
        return {"state": session.state()}

    @app.post("/api/desc")
    async def desc(req: Request):
        body = await req.json()
        session.set_desc(int(body["node_id"]), str(body.get("desc", "")))
        return {"state": session.state()}

    @app.post("/api/move")
    async def move(req: Request):
        body = await req.json()
        session.move(int(body["node_id"]), float(body["x"]), float(body["y"]))
        return {"ok": True}

    @app.post("/api/reset")
    async def reset(req: Request):
        body = await req.json()
        session.reset(root_name=str(body.get("root_name", "Claim")).strip() or "Claim")
        return {"state": session.state()}

    @app.post("/api/load")
    async def load(req: Request):
        body = await req.json()
        try:
            frames = session.load(str(body["json"]))
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        return {"state": session.state(), "frames": frames}

    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")
    return app


app = None


def _get_app():
    global app
    if app is None:
        app = create_app()
    return app


def main(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True):
    import uvicorn
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(_get_app(), host=host, port=port, log_level="info")
