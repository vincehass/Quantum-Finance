import json
import shutil

import pytest
from fastapi.testclient import TestClient

from qpm.model.world_model import ModelConfig, WorldModel


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    for prior in ("entangled-qcbm", "mixture-4"):
        m = WorldModel(ModelConfig(prior=prior))
        m.edge_shrink.fill_(1.0)
        m.save(runs / f"lagged_{prior}_s0.pt", source="synthetic")
    mp = pytest.MonkeyPatch()
    mp.setenv("QPM_RUNS", str(runs)); mp.setenv("QPM_SPEED", "4")
    from qpm.server.app import app
    with TestClient(app, base_url="http://localhost") as c:
        yield c
    mp.undo(); shutil.rmtree(runs)


def wait_for_forecast(ws):
    for _ in range(80):
        m = json.loads(ws.receive_text())
        if m["type"] == "forecast" and m["clusters"]:
            return m["clusters"][0]
    raise AssertionError("no forecast")


def test_terminal_round_trip(client):
    with client.websocket_connect("/ws", headers={"host": "localhost"}) as ws:
        cat = json.loads(ws.receive_text())
        assert cat["type"] == "catalogue" and len(cat["metas"]) >= 16
        cid = wait_for_forecast(ws)
    f = client.get(f"/api/forecast/{cid}").json()
    assert len(f["p50"]) == 4 and len(f["p50"][0]) == 32
    assert client.get(f"/api/forecast/{cid}?model=mixture-4").json()["latent"]
    w = client.post("/api/whatif", json={"cluster_id": cid, "market": f["markets"][0], "direction": "up"}).json()
    assert w["enough"] and w["after"][0] > w["before"][0]
    p = client.post("/api/alloc", json={"solver": "exact", "trust": 1.0}).json()
    assert "rows" in p
    o = client.post("/api/orders", json={"market_id": f["markets"][0], "dollars": 50}).json()
    assert o["status"] in ("filled", "partial")
    assert client.get("/api/portfolio").json()["snapshot"]["positions"]
    client.post("/api/kill")
    assert "kill switch" in client.post("/api/orders", json={"market_id": f["markets"][0], "dollars": 5}).json()["reason"]
    assert client.post("/api/settings", json={"auto": True}).status_code == 409
    client.post("/api/rearm")


def test_gateway_refuses_live_trading_and_other_sites(client):
    assert client.post("/api/live").status_code == 403
    assert client.post("/api/kill", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/portfolio", headers={"host": "evil.example:8000"}).status_code == 403
    assert client.post("/api/orders", json={"market_id": "nope", "dollars": 5}).status_code == 404
    assert client.post("/api/orders", json={"market_id": "nope", "dollars": -5}).status_code == 422
