"""End-to-end API flow: create a demo game, join, start, run a reveal, catch, debrief."""
import io
import time

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

from app.main import app, manager


def test_health():
    with TestClient(app) as c:
        assert c.get("/api/health").json()["ok"]


def test_demo_game_round_trip():
    with TestClient(app) as c:
        r = c.post("/api/games", json={"name": "t", "lat": 52.2053, "lon": 0.1218, "radius_m": 800,
                                       "reveal_interval_s": 600, "duration_min": 10, "demo": True, "clip_s": 6})
        assert r.status_code == 200
        gid, host = r.json()["game"]["id"], r.json()["host_token"]
        code = r.json()["game"]["code"]
        assert c.get(f"/api/games/by-code/{code}").json()["id"] == gid
        j = c.post(f"/api/games/{gid}/join", json={"name": "Ana", "role": "catcher"}).json()
        pid, tok = j["player"]["id"], j["token"]
        # demo games refuse a human hider
        assert c.post(f"/api/games/{gid}/join", json={"name": "H", "role": "hider"}).status_code == 400
        with c.websocket_connect(f"/ws/{gid}?player_id={pid}&token={tok}") as ws:
            assert ws.receive_json()["type"] == "state"
            assert c.post(f"/api/games/{gid}/start", json={"host_token": host}).status_code == 200
            assert c.post(f"/api/games/{gid}/record-now", json={"player_id": pid, "token": tok}).status_code == 200
            got_reveal = False
            deadline = time.time() + 60
            while time.time() < deadline and not got_reveal:
                m = ws.receive_json()
                if m["type"] == "reveal":
                    got_reveal = True
                    assert m["round"]["status"] == "done"
                    assert "truth" not in m["round"]          # catchers never see the truth mid-game
                    assert len(m["round"]["cues"]) >= 10
            assert got_reveal
        st = c.get(f"/api/games/{gid}/state", params={"player_id": pid, "token": tok}).json()
        assert all("pos" not in p for p in st["players"] if p["role"] == "hider")
        # debrief locked while running, open to host
        assert c.get(f"/api/games/{gid}/debrief").status_code == 403
        d = c.get(f"/api/games/{gid}/debrief", params={"host_token": host}).json()
        assert d["game"]["rounds"][0]["error_m"] is not None
        # catch exactly at the hider's position wins
        g = manager.games[gid]
        lat, lon = g.hider_now()
        res = c.post(f"/api/games/{gid}/catch", json={"player_id": pid, "token": tok, "lat": lat, "lon": lon}).json()
        assert res["caught"] is True
        assert c.get(f"/api/games/{gid}/state", params={"host_token": host}).json()["status"] == "ended"


def test_live_game_hider_upload_offline(monkeypatch):
    """Live mode with a human hider uploading a WAV (external APIs disabled)."""
    from app import config
    monkeypatch.setattr(config, "OFFLINE", True)
    with TestClient(app) as c:
        r = c.post("/api/games", json={"lat": 51.5, "lon": -0.1, "radius_m": 600, "demo": False,
                                       "reveal_interval_s": 600, "duration_min": 10})
        gid, host = r.json()["game"]["id"], r.json()["host_token"]
        h = c.post(f"/api/games/{gid}/join", json={"name": "X", "role": "hider"}).json()
        hp, ht = h["player"]["id"], h["token"]
        c.post(f"/api/games/{gid}/position", json={"player_id": hp, "token": ht, "lat": 51.5001, "lon": -0.1002})
        assert c.post(f"/api/games/{gid}/start", json={"host_token": host}).status_code == 200
        sr = 44100
        tone = (0.05 * np.random.default_rng(0).standard_normal(sr * 8)).astype(np.float32)
        buf = io.BytesIO()
        wavfile.write(buf, sr, (tone * 32767).astype(np.int16))
        up = c.post(f"/api/games/{gid}/clips", data={"player_id": hp, "token": ht,
                                                       "start_time_ms": str(time.time() * 1000 - 8000),
                                                       "lat": "51.5001", "lon": "-0.1002"},
                    files={"file": ("clip.wav", buf.getvalue(), "audio/wav")})
        assert up.status_code == 200, up.text
        g = manager.games[gid]
        deadline = time.time() + 30
        while time.time() < deadline and g.rounds[-1].status != "done":
            time.sleep(0.2)
        assert g.rounds[-1].status == "done"
        assert g.rounds[-1].error_m is not None


def test_instant_simulation():
    with TestClient(app) as c:
        r = c.post("/api/simulate", json={"rounds": 2, "seed": 4})
        assert r.status_code == 200
        d = c.get(f"/api/games/{r.json()['id']}/debrief").json()
        assert len(d["game"]["rounds"]) == 2 and len(d["true_path"]) > 5
