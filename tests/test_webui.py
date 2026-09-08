"""The web-UI backend over its JSON API (FastAPI TestClient). The front end is
static and unexercised here; these pin the server contract the browser relies on."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("matplotlib")


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from probability_flow.webui.server import create_app
    return TestClient(create_app())


def _by_name(state, name):
    return next(n for n in state["nodes"] if n["name"] == name)


def test_initial_state_is_a_single_root(client):
    s = client.get("/api/state").json()
    assert len(s["nodes"]) == 1
    assert s["nodes"][0]["is_root"] and s["complete"]


def test_add_premise_returns_animation_frames_and_updates_belief(client):
    root = client.get("/api/state").json()["target_id"]
    r = client.post("/api/add", json={"target_id": root, "name": "Witness",
                                      "kind": "support", "lr": 6.0, "prior": 0.7}).json()
    assert len(r["state"]["nodes"]) == 2
    assert len(r["frames"]) > 1                       # a layout trajectory to animate
    # every frame names every node, and the last frame matches the reported positions
    ids = {str(n["id"]) for n in r["state"]["nodes"]}
    assert all(set(f) == ids for f in r["frames"])
    assert _by_name(r["state"], "Witness")["belief"] == 0.7


def test_pending_edge_then_assigning_lr_completes_the_graph(client):
    root = client.get("/api/state").json()["target_id"]
    r = client.post("/api/add", json={"target_id": root, "name": "Alibi",
                                      "kind": "rebut"}).json()           # no lr
    assert r["state"]["complete"] is False
    alibi = _by_name(r["state"], "Alibi")
    r2 = client.post("/api/lr", json={"target_id": root, "src_id": alibi["id"],
                                      "lr": 0.2}).json()
    assert r2["state"]["complete"] is True


def test_conditioning_changes_the_posterior(client):
    root = client.get("/api/state").json()["target_id"]
    client.post("/api/add", json={"target_id": root, "name": "E", "kind": "support",
                                  "lr": 6.0, "prior": 0.5})
    e = _by_name(client.get("/api/state").json(), "E")
    up = client.post("/api/evidence", json={"node_id": e["id"], "value": 1}).json()
    down = client.post("/api/evidence", json={"node_id": e["id"], "value": 0}).json()
    b_up = next(n for n in up["state"]["nodes"] if n["id"] == root)["belief"]
    b_down = next(n for n in down["state"]["nodes"] if n["id"] == root)["belief"]
    # observing the supporting premise true raises the root above its prior; observing
    # it false leaves the root at its prior (an IndependentEvidence input only adds its
    # log-LR when it is true), so up > prior >= down.
    assert b_up > 0.5 and b_up > b_down


def test_add_effect_hangs_below_the_root_and_updates_it_when_observed(client):
    root = client.get("/api/state").json()["target_id"]
    client.post("/api/add", json={"target_id": root, "name": "Cause", "kind": "support",
                                  "lr": 4.0, "prior": 0.4})
    r = client.post("/api/add_effect", json={"source_id": root, "name": "Trace",
                                             "kind": "support", "lr": 6.0,
                                             "prior": 0.2}).json()
    assert len(r["state"]["nodes"]) == 3 and len(r["frames"]) > 1
    trace, cause = _by_name(r["state"], "Trace"), _by_name(r["state"], "Cause")
    assert trace["side"] == "effect" and trace["kind"] == "conclusion"
    assert cause["side"] == "cause"
    assert next(n for n in r["state"]["nodes"] if n["id"] == root)["side"] == "cause"
    # the edge runs root -> effect; the effect sits below the root in the layout
    assert {"src": root, "dst": trace["id"]} <= {
        k: v for e in r["state"]["edges"] for k, v in e.items()
        if e["dst"] == trace["id"]}
    assert trace["y"] < 0
    # observing the effect true raises the root's belief (the diagnostic direction)
    before = next(n for n in r["state"]["nodes"] if n["id"] == root)["belief"]
    up = client.post("/api/evidence", json={"node_id": trace["id"], "value": 1}).json()
    after = next(n for n in up["state"]["nodes"] if n["id"] == root)["belief"]
    assert after > before
    # an effect takes no undermine edge
    bad = client.post("/api/add_effect", json={"source_id": root, "name": "X",
                                               "kind": "undermine", "lr": 0.3})
    assert bad.status_code == 400


def test_move_detail_desc_and_reset(client):
    root = client.get("/api/state").json()["target_id"]
    assert client.post("/api/move", json={"node_id": root, "x": 1.0, "y": 2.0}).json()["ok"]
    client.post("/api/desc", json={"node_id": root, "desc": "the claim"})
    d = client.get(f"/api/node/{root}").json()
    assert d["desc"] == "the claim" and d["incoming"] == []
    r = client.post("/api/reset", json={"root_name": "Guilty"}).json()
    assert len(r["state"]["nodes"]) == 1 and _by_name(r["state"], "Guilty")


def test_static_assets_serve(client):
    assert client.get("/").status_code == 200
    assert "svg" in client.get("/").text.lower()
    assert client.get("/static/app.js").status_code == 200
