"""The 'where was this recorded?' endpoint, including flaky map servers and compressed uploads."""
import io
import shutil
import subprocess

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile

from app import config
from app.feeds import overpass
from app.main import app
from app.sim.synth import SyntheticTraffic, synthesize_clip, synthetic_world

LAT, LON, R = 52.2053, 0.1218, 800.0


class Fixed:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def pos(self, t):
        t = np.asarray(t, float)
        return np.full_like(t, self.x), np.full_like(t, self.y)


def crossing_clip_wav():
    """30 s recorded beside a signal crossing in the demo town, as a 44.1 kHz stereo WAV."""
    w = synthetic_world(R)
    tr = SyntheticTraffic(R, 1_800_000_000.0)
    tr.flights, tr.bus_routes = [], []
    x, y = w.points["signal_crossing"][0] + [8, 4]
    a = synthesize_clip(w, tr, Fixed(x, y), 1_800_000_000.0, 30, 340, seed=1)
    from scipy.signal import resample_poly
    a44 = resample_poly(a, 441, 160)
    b = io.BytesIO()
    wavfile.write(b, 44100, (np.column_stack([a44, a44]) * 32767).astype(np.int16))
    return b.getvalue(), (x, y)


@pytest.fixture(autouse=True)
def online(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OFFLINE", False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    # Never hit the real aircraft API in tests.
    from app.main import manager
    monkeypatch.setattr(manager.opensky, "fetch_states", lambda *a, **k: [])


def post(c, data, **form):
    f = {"lat": str(LAT), "lon": str(LON), "radius_m": str(R)}
    f.update({k: str(v) for k, v in form.items()})
    return c.post("/api/analyse", data=f, files={"file": ("clip.wav", data, "audio/wav")})


def test_demo_map_finds_crossing():
    wav, (x, y) = crossing_clip_wav()
    with TestClient(app) as c:
        r = post(c, wav, demo_map="true")
        assert r.status_code == 200, r.text
        js = r.json()
        keys = {cu["key"]: cu for cu in js["cues"]}
        assert keys["crossing"]["strength"] > 0.5
        from app.geo import LocalFrame
        bx, by = LocalFrame(LAT, LON).to_xy(js["best_lat"], js["best_lon"])
        crossings = synthetic_world(R).points["signal_crossing"]
        assert np.min(np.hypot(crossings[:, 0] - bx, crossings[:, 1] - by)) < 80   # lands on a crossing


def test_overpass_all_mirrors_502(monkeypatch):
    calls = []

    def boom(url, **kw):
        calls.append(url)
        req = httpx.Request("POST", url)
        return httpx.Response(502, request=req, text="Bad Gateway")

    monkeypatch.setattr(httpx, "post", boom)
    monkeypatch.setattr("time.sleep", lambda s: None)
    wav, _ = crossing_clip_wav()
    with TestClient(app) as c:
        r = post(c, wav)
        assert r.status_code == 200, r.text
        js = r.json()
        assert any("OpenStreetMap unavailable" in n for n in js["notes"])
        assert len(set(calls)) >= 3                     # tried several mirrors
        assert js["map"]["source"] == "empty"


def test_overpass_first_mirror_502_then_ok_and_cached(monkeypatch):
    calls = []
    sample = {"elements": [
        {"type": "node", "id": 1, "lat": LAT + 0.0005, "lon": LON + 0.0003,
         "tags": {"highway": "traffic_signals", "crossing": "traffic_signals"}},
        {"type": "way", "id": 2, "tags": {"waterway": "river", "name": "River Cam"},
         "geometry": [{"lat": LAT + 0.003, "lon": LON - 0.01}, {"lat": LAT + 0.003, "lon": LON + 0.01}]},
        {"type": "node", "id": 3, "lat": LAT - 0.002, "lon": LON, "tags": {"amenity": "place_of_worship", "name": "St Bene't's"}},
    ]}

    def flaky(url, **kw):
        calls.append(url)
        req = httpx.Request("POST", url)
        if len(calls) == 1:
            return httpx.Response(502, request=req, text="Bad Gateway")
        return httpx.Response(200, request=req, json=sample)

    monkeypatch.setattr(httpx, "post", flaky)
    wav, _ = crossing_clip_wav()
    with TestClient(app) as c:
        r = post(c, wav)
        assert r.status_code == 200, r.text
        js = r.json()
        assert js["map"]["source"] == "osm"
        assert js["map"]["features"]["signal_crossing"] >= 1
        n_calls = len(calls)
        r2 = post(c, wav)                                # second time: served from the disk cache
        assert r2.status_code == 200
        assert len(calls) == n_calls


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_m4a_upload(tmp_path):
    wav, _ = crossing_clip_wav()
    src, out = tmp_path / "a.wav", tmp_path / "a.m4a"
    src.write_bytes(wav)
    # No '+faststart': the index stays at the end of the file, like many phone recordings.
    if subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:a", "aac", str(out)]).returncode:
        pytest.skip("no aac encoder")
    with TestClient(app) as c:
        r = c.post("/api/analyse", data={"lat": LAT, "lon": LON, "radius_m": R, "demo_map": "true"},
                   files={"file": ("memo.m4a", out.read_bytes(), "audio/mp4")})
        assert r.status_code == 200, r.text
        assert r.json()["audio"]["decoder"] == "ffmpeg"


def test_too_short_and_garbage():
    with TestClient(app) as c:
        b = io.BytesIO()
        wavfile.write(b, 16000, np.zeros(16000 * 2, dtype=np.int16))
        r = post(c, b.getvalue(), demo_map="true")
        assert r.status_code == 400 and "at least 5 s" in r.json()["detail"]
        r = post(c, b"definitely not audio" * 50, demo_map="true")
        assert r.status_code == 400
