"""Echo X API server (FastAPI).

Run:  uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional

from pydantic import BaseModel, Field

from . import config
from .analysis import analyse
from .audio.io import AudioDecodeError, load_audio_bytes
from .cues import Context
from .feeds import opensky, overpass
from .feeds.tracks import TrackStore
from .fusion import GridFilter
from .game import Game, GameManager, Player, simulate_game
from .geo import Grid, LocalFrame
from .sim.synth import synthetic_world

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("echox")

app = FastAPI(title="Echo X", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
manager = GameManager()
SIM_PATHS: dict[str, list] = {}


# ------------------------------------------------------------------ models
class CreateGame(BaseModel):
    name: str = "Echo X game"
    lat: float
    lon: float
    radius_m: float = Field(1000, ge=200, le=3000)
    reveal_interval_s: float = Field(240, ge=30, le=1800)
    duration_min: float = Field(45, ge=2, le=240)
    demo: bool = False
    clip_s: float = Field(30, ge=5, le=120)


class JoinGame(BaseModel):
    name: str
    role: str = Field(pattern="^(hider|catcher)$")


class Auth(BaseModel):
    player_id: Optional[str] = None
    token: Optional[str] = None
    host_token: Optional[str] = None


class Position(Auth):
    lat: float
    lon: float
    acc: Optional[float] = None


class Catch(Auth):
    lat: float
    lon: float


class Simulate(BaseModel):
    lat: float = 52.2053
    lon: float = 0.1218
    radius_m: float = 1000
    rounds: int = Field(8, ge=1, le=20)
    seed: int = 1


# ------------------------------------------------------------------ helpers
def get_game(game_id: str) -> Game:
    g = manager.games.get(game_id)
    if not g:
        raise HTTPException(404, "game not found")
    return g


def auth_player(g: Game, a: Auth, allow_host: bool = False) -> Player | None:
    """Returns the Player, or None for the host (when allowed)."""
    if allow_host and a.host_token and a.host_token == g.host_token:
        return None
    p = g.players.get(a.player_id or "")
    if not p or p.token != a.token:
        raise HTTPException(403, "bad player credentials")
    return p


def can_see_truth(g: Game, host_token: Optional[str]) -> bool:
    return g.status == "ended" or (host_token is not None and host_token == g.host_token)


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    return {"ok": True, "offline": config.OFFLINE, "opensky_auth": manager.opensky.authenticated,
            "bods": bool(config.BODS_API_KEY), "games": len(manager.games), "time": time.time()}


@app.post("/api/games")
async def create_game(body: CreateGame):
    g = manager.create(name=body.name, lat=body.lat, lon=body.lon, radius_m=body.radius_m,
                       reveal_interval_s=body.reveal_interval_s, duration_min=body.duration_min, demo=body.demo,
                       clip_s=body.clip_s, plane_clip_s=max(body.clip_s, 60.0))
    asyncio.create_task(manager.load_world(g))
    return {"game": g.public_state(None), "host_token": g.host_token}


@app.get("/api/games/by-code/{code}")
def by_code(code: str):
    for g in manager.games.values():
        if g.code == code.upper().strip():
            return {"id": g.id, "name": g.name, "status": g.status, "demo": g.demo,
                    "has_hider": g.hider() is not None}
    raise HTTPException(404, "no game with that code")


@app.post("/api/games/{game_id}/join")
async def join(game_id: str, body: JoinGame):
    g = get_game(game_id)
    if g.status == "ended":
        raise HTTPException(400, "game has ended")
    try:
        p = manager.join(g, body.name, body.role)
    except ValueError as e:
        raise HTTPException(400, str(e))
    await manager.broadcast_state(g)
    return {"player": {"id": p.id, "name": p.name, "role": p.role}, "token": p.token, "game": g.public_state(p)}


@app.post("/api/games/{game_id}/start")
async def start(game_id: str, a: Auth):
    g = get_game(game_id)
    auth_player(g, a, allow_host=True)
    try:
        await manager.start(g)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.get("/api/games/{game_id}/state")
def state(game_id: str, player_id: Optional[str] = None, token: Optional[str] = None, host_token: Optional[str] = None):
    g = get_game(game_id)
    viewer = None
    if not (host_token and host_token == g.host_token):
        viewer = auth_player(g, Auth(player_id=player_id, token=token))
    return g.public_state(viewer)


@app.get("/api/games/{game_id}/map")
def game_map(game_id: str):
    g = get_game(game_id)
    return {"layers": g.world.to_geojson_like(g.frame), "summary": g.world.summary()}


@app.post("/api/games/{game_id}/position")
async def position(game_id: str, body: Position):
    g = get_game(game_id)
    p = auth_player(g, body)
    p.positions.append((time.time(), body.lat, body.lon, body.acc))
    p.positions = p.positions[-2000:]
    return {"ok": True}


@app.post("/api/games/{game_id}/clips")
async def upload_clip(game_id: str, player_id: str = Form(...), token: str = Form(...),
                      start_time_ms: Optional[float] = Form(None), round_index: Optional[int] = Form(None),
                      lat: Optional[float] = Form(None), lon: Optional[float] = Form(None),
                      file: UploadFile = File(...)):
    g = get_game(game_id)
    p = auth_player(g, Auth(player_id=player_id, token=token))
    if g.status != "running":
        raise HTTPException(400, "game is not running")
    data = await file.read()
    if lat is not None and lon is not None:
        t_mid = (start_time_ms / 1000.0) if start_time_ms else time.time()
        p.positions.append((t_mid, lat, lon, None))
    try:
        r = await manager.receive_clip(g, p, data, start_time_ms / 1000.0 if start_time_ms else None, round_index)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"could not read audio (WAV expected): {e}")
    return {"ok": True, "round": r.index}


@app.post("/api/games/{game_id}/record-now")
async def record_now(game_id: str, a: Auth):
    g = get_game(game_id)
    auth_player(g, a, allow_host=True)
    if g.status != "running":
        raise HTTPException(400, "game is not running")
    if g.active_round():
        raise HTTPException(400, "a reveal is already in progress")
    await manager.start_round(g, "manual")
    return {"ok": True}


@app.post("/api/games/{game_id}/catch")
async def catch(game_id: str, body: Catch):
    g = get_game(game_id)
    p = auth_player(g, body)
    try:
        return await manager.try_catch(g, p, body.lat, body.lon)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/games/{game_id}/end")
async def end(game_id: str, a: Auth):
    g = get_game(game_id)
    auth_player(g, a, allow_host=True)
    await manager.end(g, "nobody", "ended by host")
    return {"ok": True}


@app.get("/api/games/{game_id}/debrief")
def debrief(game_id: str, host_token: Optional[str] = None):
    g = get_game(game_id)
    if not can_see_truth(g, host_token):
        raise HTTPException(403, "debrief is available when the game ends")
    if g.id in SIM_PATHS:
        path = SIM_PATHS[g.id]
    elif g.demo and g.sim_hider and g.started_at:
        t_end = time.time() if g.status == "running" else max([r.t_start + r.duration for r in g.rounds] + [g.started_at])
        ts = np.arange(g.started_at, t_end + 1, 10.0)
        px, py = g.sim_hider.pos(ts)
        la, lo = g.frame.to_latlon(px, py)
        path = [[float(a), float(b), float(t)] for a, b, t in zip(la, lo, ts)]
    else:
        h = g.hider()
        path = [[p[1], p[2], p[0]] for p in (h.positions if h else [])]
    errs = [r.error_m for r in g.rounds if r.error_m is not None]
    return {"game": g.public_state(None), "true_path": path,
            "stats": {"reveals": len(g.rounds), "median_error_m": float(np.median(errs)) if errs else None,
                      "best_error_m": float(min(errs)) if errs else None},
            "layers": g.world.to_geojson_like(g.frame)}


@app.get("/api/games/{game_id}/clips/{index}")
def get_clip(game_id: str, index: int, host_token: Optional[str] = None):
    g = get_game(game_id)
    if not can_see_truth(g, host_token):
        raise HTTPException(403, "clips are available when the game ends")
    path = g.data_dir / f"clip_{index:02d}.wav"
    if not path.exists():
        raise HTTPException(404, "no clip")
    return FileResponse(path, media_type="audio/wav")


@app.post("/api/simulate")
async def simulate(body: Simulate):
    out = await asyncio.to_thread(simulate_game, body.lat, body.lon, body.radius_m, body.rounds, 150.0, body.seed)
    g: Game = out["game"]
    manager.games[g.id] = g
    manager.sockets[g.id] = {}
    SIM_PATHS[g.id] = out["path"]
    g.save()
    return {"id": g.id}


@app.post("/api/analyse")
async def analyse_upload(lat: float = Form(...), lon: float = Form(...), radius_m: float = Form(1000),
                         start_time_ms: Optional[float] = Form(None), demo_map: bool = Form(False),
                         file: UploadFile = File(...)):
    """One-off: 'where was this recorded?' for any audio file, within a zone you choose."""
    t_req = time.time()
    data = await file.read()
    try:
        x, sr, info = await asyncio.to_thread(load_audio_bytes, data)
    except AudioDecodeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"could not decode audio: {e}")
    dur = len(x) / sr
    if dur < 5:
        raise HTTPException(400, f"recording is only {dur:.1f} s long; at least 5 s is needed (30-60 s is best)")
    frame = LocalFrame(lat, lon)
    grid = Grid(frame, radius_m, max(20.0, min(60.0, radius_m / 35.0)))
    notes = []
    if info.get("warning"):
        notes.append(info["warning"])
    if info.get("trimmed_to_s"):
        notes.append(f"only the first {info['trimmed_to_s']:.0f} s were analysed")
    t0 = start_time_ms / 1000.0 if start_time_ms else time.time() - dur
    age = time.time() - (t0 + dur)
    stages = {"decode_s": round(time.time() - t_req, 2)}

    # Map features
    t = time.time()
    if demo_map or config.OFFLINE:
        world = synthetic_world(radius_m)
        if not demo_map:
            notes.append("offline mode: used the synthetic demo town")
    else:
        try:
            world = await asyncio.to_thread(overpass.build_osm_world, grid)
        except Exception as e:
            from .world import World
            world = World(source="empty")
            notes.append(f"OpenStreetMap unavailable, map-based cues skipped ({str(e)[:120]})")
    stages["map_s"] = round(time.time() - t, 2)

    # Aircraft around the recording time
    t = time.time()
    ac, bs = TrackStore("aircraft"), TrackStore("bus")
    if demo_map or config.OFFLINE:
        pass
    elif age < 140:
        try:
            states = await asyncio.to_thread(manager.opensky.fetch_states, grid.bbox(30000))
            n = opensky.ingest_states(states, ac, frame)
            notes.append(f"{n} aircraft in the area right now were checked against the recording")
        except Exception as e:
            notes.append(f"live aircraft unavailable ({str(e)[:100]})")
    elif age < 3500 and manager.opensky.authenticated:
        try:
            for at in (t0, t0 + dur / 2, t0 + dur):
                states = await asyncio.to_thread(manager.opensky.fetch_states, grid.bbox(30000), at)
                opensky.ingest_states(states, ac, frame)
            notes.append("aircraft history from OpenSky checked against the recording")
        except Exception as e:
            notes.append(f"aircraft history unavailable ({str(e)[:100]})")
    else:
        notes.append("plane matching skipped: the recording is older than ~2 minutes "
                     "(add OpenSky credentials to check up to 1 hour back)")
    stages["aircraft_s"] = round(time.time() - t, 2)

    t = time.time()
    weather = None
    c = config.SPEED_OF_SOUND_20C
    ctx = Context(grid=grid, world=world, aircraft=ac, buses=bs, clip_start=t0, clip_duration=dur,
                  speed_of_sound=c, weather=weather)
    flt = GridFilter(grid, t0)
    try:
        res = await asyncio.to_thread(analyse, x, sr, ctx, flt, True)
    except Exception as e:
        log.exception("analysis failed")
        raise HTTPException(500, f"analysis failed: {e}")
    stages["analysis_s"] = round(time.time() - t, 2)
    res.pop("best_xy", None)
    res.pop("prior_best_xy", None)
    res["cells"] = flt.cells_for_display()
    res["cell_m"] = grid.cell_m
    res["notes"] = notes
    res["audio"] = info
    res["stages"] = stages
    res["map"] = world.summary()
    res["layers"] = world.to_geojson_like(frame)
    return JSONResponse(res)


# ------------------------------------------------------------------ websocket
@app.websocket("/ws/{game_id}")
async def ws_endpoint(ws: WebSocket, game_id: str, player_id: str = "", token: str = "", host_token: str = ""):
    g = manager.games.get(game_id)
    await ws.accept()
    if not g:
        await ws.send_json({"type": "error", "message": "game not found"})
        await ws.close()
        return
    if host_token and host_token == g.host_token:
        pid, viewer = "host", None
    else:
        p = g.players.get(player_id)
        if not p or p.token != token:
            await ws.send_json({"type": "error", "message": "bad credentials"})
            await ws.close()
            return
        pid, viewer = p.id, p
    manager.register(g, pid, ws)
    try:
        await ws.send_json({"type": "state", "game": g.public_state(viewer)})
        if g.filter is not None:
            await manager.broadcast_cloud(g)
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"type": "pong", "server_time": time.time()})
    except WebSocketDisconnect:
        pass
    finally:
        manager.unregister(g, pid, ws)


# ------------------------------------------------------------------ static frontend (after `npm run build`)
DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        f = DIST / full_path
        if full_path and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
