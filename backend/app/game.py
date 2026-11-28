"""Game state, rounds (reveals), live feed polling and the demo simulation."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .analysis import analyse
from .audio.io import load_wav_bytes, to_wav_bytes
from .cues import Context
from .feeds import bods, misc, opensky, overpass
from .feeds.tracks import TrackStore
from .fusion import GridFilter
from .geo import Grid, LocalFrame, haversine_m
from .sim.synth import SimHider, SyntheticTraffic, synthesize_clip, synthetic_world
from .world import World

log = logging.getLogger("echox.game")


@dataclass
class Player:
    id: str
    name: str
    role: str                      # "hider" | "catcher" | "host"
    token: str
    positions: list = field(default_factory=list)   # (t, lat, lon, acc)
    caught_attempts: int = 0

    def last_pos(self):
        return self.positions[-1] if self.positions else None


@dataclass
class Round:
    index: int
    reason: str                    # "timer" | "plane" | "manual"
    t_start: float
    duration: float
    status: str = "recording"      # recording | analysing | done | failed
    t_reveal: float | None = None
    result: dict | None = None
    truth: tuple | None = None     # (lat, lon)
    error_m: float | None = None
    clip_path: str | None = None

    def public(self, include_truth: bool) -> dict:
        d = {"index": self.index, "reason": self.reason, "t_start": self.t_start, "duration": self.duration,
             "status": self.status, "t_reveal": self.t_reveal}
        if self.result:
            r = self.result
            d.update({"best": [r["best_lat"], r["best_lon"]], "radius50_m": r["radius50_m"],
                      "radius80_m": r["radius80_m"], "cues": r["cues"], "analysis_s": r["analysis_s"],
                      "hotspots": r.get("hotspots", [])})
        if include_truth:
            d.update({"truth": list(self.truth) if self.truth else None, "error_m": self.error_m})
        return d


class Game:
    def __init__(self, name: str, lat: float, lon: float, radius_m: float, reveal_interval_s: float,
                 duration_min: float, demo: bool, clip_s: float = 30.0, plane_clip_s: float = 60.0):
        self.id = uuid.uuid4().hex[:10]
        self.code = "".join(secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(5))
        self.name = name
        self.center = (lat, lon)
        self.radius_m = radius_m
        self.reveal_interval_s = reveal_interval_s
        self.duration_min = duration_min
        self.demo = demo
        self.clip_s = clip_s
        self.plane_clip_s = plane_clip_s
        self.frame = LocalFrame(lat, lon)
        cell = max(20.0, min(60.0, radius_m / 35.0))
        self.grid = Grid(self.frame, radius_m, cell)
        self.world: World = World(source="loading")
        self.aircraft = TrackStore("aircraft")
        self.buses = TrackStore("bus")
        self.weather: dict | None = None
        self.players: dict[str, Player] = {}
        self.rounds: list[Round] = []
        self.status = "lobby"
        self.winner: str | None = None
        self.end_reason: str | None = None
        self.created = time.time()
        self.started_at: float | None = None
        self.filter: GridFilter | None = None
        self.events: list = []
        self.host_token = secrets.token_urlsafe(12)
        self.lock = asyncio.Lock()
        self.data_dir = config.DATA_DIR / "games" / self.id
        self.data_dir.mkdir(parents=True, exist_ok=True)
        # demo
        self.sim_traffic: SyntheticTraffic | None = None
        self.sim_hider: SimHider | None = None
        self.c = config.SPEED_OF_SOUND_20C
        self.last_round_start = 0.0

    # ---------------------------------------------------------------- helpers
    def log(self, msg: str):
        self.events.append({"t": time.time(), "msg": msg})
        self.events = self.events[-200:]
        log.info("[%s] %s", self.code, msg)

    def hider(self) -> Player | None:
        for p in self.players.values():
            if p.role == "hider":
                return p
        return None

    def active_round(self) -> Round | None:
        for r in reversed(self.rounds):
            if r.status in ("recording", "analysing"):
                return r
        return None

    def truth_at(self, t: float):
        if self.demo and self.sim_hider:
            x, y = self.sim_hider.pos(t)
            lat, lon = self.frame.to_latlon(float(x), float(y))
            return float(lat), float(lon)
        h = self.hider()
        if not h or not h.positions:
            return None
        best = min(h.positions, key=lambda p: abs(p[0] - t))
        if abs(best[0] - t) > 180:
            return None
        return best[1], best[2]

    def hider_now(self):
        return self.truth_at(time.time())

    def public_state(self, viewer: Player | None) -> dict:
        role = viewer.role if viewer else "host"
        reveal_truth = self.status == "ended" or role == "host"
        players = []
        for p in self.players.values():
            item = {"id": p.id, "name": p.name, "role": p.role}
            lp = p.last_pos()
            show = p.role != "hider" or reveal_truth or (viewer and viewer.id == p.id)
            if lp and show:
                item["pos"] = [lp[1], lp[2]]
            players.append(item)
        if self.demo and reveal_truth and self.sim_hider:
            hn = self.hider_now()
            if hn:
                players.append({"id": "simhider", "name": "Simulated hider", "role": "hider", "pos": list(hn)})
        return {
            "id": self.id, "code": self.code, "name": self.name, "status": self.status, "demo": self.demo,
            "center": list(self.center), "radius_m": self.radius_m, "reveal_interval_s": self.reveal_interval_s,
            "duration_min": self.duration_min, "started_at": self.started_at, "winner": self.winner,
            "end_reason": self.end_reason, "players": players,
            "rounds": [r.public(reveal_truth) for r in self.rounds],
            "world": self.world.summary(),
            "feeds": {"aircraft": self.aircraft.status, "buses": self.buses.status,
                      "weather": self.weather, "speed_of_sound": round(self.c, 1)},
            "events": self.events[-15:],
            "server_time": time.time(),
        }

    def save(self):
        out = self.public_state(None)
        (self.data_dir / "game.json").write_text(json.dumps(out, indent=1, default=float))


class GameManager:
    def __init__(self):
        self.games: dict[str, Game] = {}
        self.sockets: dict[str, dict[str, set]] = {}   # game_id -> player_id -> websockets
        self.tasks: dict[str, list[asyncio.Task]] = {}
        self.opensky = opensky.OpenSkyClient()

    # ---------------------------------------------------------------- lifecycle
    def create(self, **kw) -> Game:
        g = Game(**kw)
        self.games[g.id] = g
        self.sockets[g.id] = {}
        if g.demo:
            g.world = synthetic_world(g.radius_m)
            g.aircraft.status = "simulated"
            g.buses.status = "simulated"
            g.weather = {"temperature_c": 10.0, "rain_mm": 0.0, "wind_kmh": 8.0, "simulated": True}
            g.c = config.speed_of_sound(10.0)
        g.log(f"game created ({'demo' if g.demo else 'live'}) at {g.center[0]:.5f},{g.center[1]:.5f}, r={g.radius_m:.0f} m")
        return g

    async def load_world(self, g: Game):
        if g.demo:
            return
        if config.OFFLINE:
            g.world = World(source="empty", notes=["offline mode: no map features"])
            return
        try:
            g.world = await asyncio.to_thread(overpass.build_osm_world, g.grid)
            g.log(f"map loaded from OpenStreetMap: {g.world.summary()['features']}")
        except Exception as e:
            g.world = World(source="empty", notes=[f"OpenStreetMap unavailable: {e}"])
            g.log(f"map load failed ({e}); continuing with sound-only cues")
        try:
            g.weather = await asyncio.to_thread(misc.fetch_weather, *g.center)
            g.c = config.speed_of_sound(g.weather.get("temperature_c"))
            g.log(f"weather: {g.weather}")
        except Exception as e:
            g.log(f"weather unavailable: {e}")
        await self.broadcast_state(g)

    def join(self, g: Game, name: str, role: str) -> Player:
        if role == "hider" and g.hider() is not None:
            raise ValueError("this game already has a hider")
        if role == "hider" and g.demo:
            raise ValueError("demo games use a simulated hider; join as a catcher")
        p = Player(id=uuid.uuid4().hex[:8], name=name[:24] or role, role=role, token=secrets.token_urlsafe(10))
        g.players[p.id] = p
        g.log(f"{p.name} joined as {role}")
        return p

    async def start(self, g: Game):
        if g.status != "lobby":
            return
        if not g.demo and g.hider() is None:
            raise ValueError("a hider must join before starting")
        now = time.time()
        g.status = "running"
        g.started_at = now
        if g.demo:
            g.sim_traffic = SyntheticTraffic(g.radius_m, now, plane_every_s=110.0)
            g.sim_hider = SimHider(g.radius_m, now - 60)
            start_xy = g.sim_hider.pos(now)
        else:
            lp = g.hider().last_pos()
            start_xy = g.frame.to_xy(lp[1], lp[2]) if lp else None
        g.filter = GridFilter(g.grid, now, start_xy=(float(start_xy[0]), float(start_xy[1])) if start_xy is not None else None,
                              start_sigma=120.0)
        g.last_round_start = now
        g.log("game started: hider has a head start")
        self.tasks[g.id] = [asyncio.create_task(self._loop(g))]
        if not g.demo:
            self.tasks[g.id] += [asyncio.create_task(self._poll_aircraft(g)), asyncio.create_task(self._poll_buses(g))]
        await self.broadcast_state(g)

    async def end(self, g: Game, winner: str, reason: str):
        if g.status == "ended":
            return
        g.status = "ended"
        g.winner = winner
        g.end_reason = reason
        g.log(f"game over: {winner} win ({reason})")
        g.save()
        await self.broadcast(g, {"type": "ended", "winner": winner, "reason": reason})
        await self.broadcast_state(g)
        for t in self.tasks.get(g.id, []):
            if t is not asyncio.current_task():
                t.cancel()

    # ---------------------------------------------------------------- feeds
    async def _poll_aircraft(self, g: Game):
        if config.OFFLINE:
            g.aircraft.status = "offline"
            return
        bbox = g.grid.bbox(30000)
        while g.status == "running":
            try:
                states = await asyncio.to_thread(self.opensky.fetch_states, bbox)
                n = opensky.ingest_states(states, g.aircraft, g.frame)
                g.aircraft.status = f"ok: {n} aircraft ({'authenticated' if self.opensky.authenticated else 'anonymous'})"
                g.aircraft.prune(time.time() - 3600)
            except Exception as e:
                g.aircraft.status = f"error: {str(e)[:120]}"
            await asyncio.sleep(self.opensky.poll_interval_s)

    async def _poll_buses(self, g: Game):
        if config.OFFLINE or not config.BODS_API_KEY:
            g.buses.status = "disabled (set BODS_API_KEY)" if not config.BODS_API_KEY else "offline"
            return
        bbox = g.grid.bbox(1500)
        while g.status == "running":
            try:
                xml = await asyncio.to_thread(bods.fetch_siri, bbox)
                n = bods.ingest_siri(xml, g.buses, g.frame)
                g.buses.status = f"ok: {n} buses"
                g.buses.prune(time.time() - 3600)
            except Exception as e:
                g.buses.status = f"error: {str(e)[:120]}"
            await asyncio.sleep(20)

    # ---------------------------------------------------------------- main loop
    def _plane_incoming(self, g: Game, now: float) -> bool:
        ts = np.arange(now + 20, now + 80, 5.0)
        for tr in g.aircraft.tracks():
            p = tr.position(ts)
            if np.isnan(p).all():
                continue
            d = np.hypot(p[:, 0], p[:, 1])
            if np.nanmin(d) < g.radius_m + 1500 and np.nanmin(p[:, 2]) < 2000:
                return True
        return False

    async def _loop(self, g: Game):
        last_cloud = 0.0
        try:
            while g.status == "running":
                now = time.time()
                if g.demo and g.sim_traffic:
                    g.sim_traffic.publish(now, g.aircraft, g.buses)
                if now - g.started_at > g.duration_min * 60:
                    await self.end(g, "hider", "time ran out")
                    break
                active = g.active_round()
                if active is None:
                    since = now - g.last_round_start
                    if since >= g.reveal_interval_s:
                        await self.start_round(g, "timer")
                    elif since >= 75 and self._plane_incoming(g, now):
                        await self.start_round(g, "plane")
                elif active.status == "recording" and now > active.t_start + active.duration + 90:
                    active.status = "failed"
                    g.log(f"reveal {active.index}: no clip arrived from the hider")
                    await self.broadcast_state(g)
                if now - last_cloud >= 3 and g.filter is not None:
                    last_cloud = now
                    await self.broadcast_cloud(g)
                await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("game loop crashed")

    async def start_round(self, g: Game, reason: str):
        dur = g.plane_clip_s if reason == "plane" else g.clip_s
        now = time.time()
        r = Round(index=len(g.rounds) + 1, reason=reason, t_start=now, duration=dur)
        g.rounds.append(r)
        g.last_round_start = now
        g.log(f"reveal {r.index}: recording {dur:.0f}s ({reason})")
        if g.demo:
            asyncio.create_task(self._demo_record(g, r))
        else:
            h = g.hider()
            await self.send_to(g, h.id, {"type": "record_now", "round": r.index, "duration": dur})
        await self.broadcast(g, {"type": "recording", "round": r.index, "duration": dur, "reason": reason})
        await self.broadcast_state(g)

    async def _demo_record(self, g: Game, r: Round):
        await asyncio.sleep(r.duration + 1)
        g.sim_traffic.publish(time.time(), g.aircraft, g.buses)
        x = await asyncio.to_thread(synthesize_clip, g.world, g.sim_traffic, g.sim_hider, r.t_start, r.duration,
                                    g.c, r.index)
        await self.process_clip(g, r, x, r.t_start)

    async def receive_clip(self, g: Game, player: Player, data: bytes, start_time: float | None, round_index: int | None):
        if player.role != "hider":
            raise ValueError("only the hider uploads clips")
        x, sr = load_wav_bytes(data)
        dur = len(x) / sr
        if dur < 5:
            raise ValueError("clip shorter than 5 s")
        t0 = start_time if start_time else time.time() - dur
        r = None
        if round_index:
            r = next((q for q in g.rounds if q.index == round_index), None)
        if r is None:
            r = Round(index=len(g.rounds) + 1, reason="manual", t_start=t0, duration=dur)
            g.rounds.append(r)
        r.t_start, r.duration = t0, dur
        (g.data_dir / f"clip_{r.index:02d}.wav").write_bytes(data)
        r.clip_path = str(g.data_dir / f"clip_{r.index:02d}.wav")
        asyncio.create_task(self.process_clip(g, r, x, t0))
        return r

    async def process_clip(self, g: Game, r: Round, x: np.ndarray, t0: float):
        r.status = "analysing"
        await self.broadcast_state(g)
        if r.clip_path is None:
            path = g.data_dir / f"clip_{r.index:02d}.wav"
            path.write_bytes(to_wav_bytes(x, config.ANALYSIS_SR))
            r.clip_path = str(path)
        ctx = Context(grid=g.grid, world=g.world, aircraft=g.aircraft, buses=g.buses, clip_start=t0,
                      clip_duration=len(x) / config.ANALYSIS_SR, speed_of_sound=g.c, weather=g.weather)
        try:
            if not g.demo and not config.OFFLINE:
                try:
                    ctx.grid_freq = await asyncio.to_thread(misc.fetch_grid_frequency, t0 - 60, t0 + ctx.clip_duration + 60)
                except Exception:
                    ctx.grid_freq = None
            async with g.lock:
                res = await asyncio.to_thread(analyse, x, config.ANALYSIS_SR, ctx, g.filter, not g.demo)
            r.result = res
            r.t_reveal = time.time()
            r.status = "done"
            truth = g.truth_at(t0 + ctx.clip_duration / 2)
            if truth:
                r.truth = truth
                r.error_m = round(haversine_m(res["best_lat"], res["best_lon"], truth[0], truth[1]), 0)
            g.log(f"reveal {r.index}: best guess ±{res['radius50_m']:.0f} m from {res['spatial_cues_used']} cues"
                  + (f" (error {r.error_m:.0f} m)" if r.error_m is not None else ""))
            g.save()
        except Exception as e:
            log.exception("analysis failed")
            r.status = "failed"
            g.log(f"reveal {r.index} failed: {e}")
        await self.broadcast(g, {"type": "reveal", "round": r.public(False)})
        await self.broadcast_state(g)
        await self.broadcast_cloud(g)

    # ---------------------------------------------------------------- catching
    async def try_catch(self, g: Game, player: Player, lat: float, lon: float) -> dict:
        if g.status != "running":
            raise ValueError("game is not running")
        if player.role != "catcher":
            raise ValueError("only catchers can catch")
        truth = g.hider_now()
        if truth is None:
            raise ValueError("hider position unknown right now")
        d = haversine_m(lat, lon, truth[0], truth[1])
        player.caught_attempts += 1
        if d <= config.CATCH_RADIUS_M:
            await self.end(g, "catchers", f"{player.name} caught the hider ({d:.0f} m away)")
            return {"caught": True, "distance_m": round(d)}
        g.log(f"{player.name} tried to catch: missed")
        await self.broadcast_state(g)
        hint = "warm" if d < 150 else ("lukewarm" if d < 400 else "cold")
        return {"caught": False, "hint": hint}

    # ---------------------------------------------------------------- websockets
    def register(self, g: Game, player_id: str, ws):
        self.sockets.setdefault(g.id, {}).setdefault(player_id, set()).add(ws)

    def unregister(self, g: Game, player_id: str, ws):
        self.sockets.get(g.id, {}).get(player_id, set()).discard(ws)

    async def send_to(self, g: Game, player_id: str, msg: dict):
        for ws in list(self.sockets.get(g.id, {}).get(player_id, set())):
            try:
                await ws.send_json(msg)
            except Exception:
                self.unregister(g, player_id, ws)

    async def broadcast(self, g: Game, msg: dict):
        for pid in list(self.sockets.get(g.id, {})):
            await self.send_to(g, pid, msg)

    async def broadcast_state(self, g: Game):
        for pid in list(self.sockets.get(g.id, {})):
            viewer = g.players.get(pid)
            await self.send_to(g, pid, {"type": "state", "game": g.public_state(viewer)})

    async def broadcast_cloud(self, g: Game):
        if g.filter is None:
            return
        now = time.time()
        last = next((r for r in reversed(g.rounds) if r.status == "done"), None)
        p = g.filter.preview(now)
        msg = {
            "type": "cloud",
            "cells": g.filter.cells_for_display(p),
            "cell_m": g.grid.cell_m,
            "radius50_m": round(g.filter.radius_containing(0.5, p)),
            "last_reveal": last.t_reveal if last else None,
            "last_clip_mid": (last.t_start + last.duration / 2) if last else g.started_at,
            "aircraft": [a for a in g.aircraft.snapshot(now, g.frame) if a["alt"] < 4000][:30],
            "buses": g.buses.snapshot(now, g.frame)[:40],
            "server_time": now,
        }
        await self.broadcast(g, msg)


# ---------------------------------------------------------------- offline simulation (no waiting)
def simulate_game(lat: float = 52.2053, lon: float = 0.1218, radius_m: float = 1000.0, rounds: int = 8,
                  interval_s: float = 150.0, seed: int = 1) -> dict:
    """Run a whole demo game instantly with a fake clock. Returns per-round errors."""
    g = Game("Instant simulation", lat, lon, radius_m, interval_s, 60, True)
    g.world = synthetic_world(radius_m)
    t0 = 1_800_000_000.0 + seed * 10000
    traffic = SyntheticTraffic(radius_m, t0, seed=seed + 2, plane_every_s=interval_s * 1.1)
    hider = SimHider(radius_m, t0 - 60, seed=seed + 10)
    g.sim_traffic, g.sim_hider = traffic, hider
    g.status, g.started_at = "running", t0
    g.c = config.speed_of_sound(10.0)
    sx, sy = hider.pos(t0)
    g.filter = GridFilter(g.grid, t0, start_xy=(float(sx), float(sy)), start_sigma=120.0)
    t = t0
    upcoming = sorted(f["t_cpa"] for f in traffic.flights)
    for k in range(rounds):
        t_next = t + interval_s
        plane = [tc for tc in upcoming if t + 60 < tc - 30 < t_next]
        reason = "timer"
        if plane and k % 2 == 0:
            start, dur, reason = plane[0] - 30, 60.0, "plane"
        else:
            start, dur = t_next, 30.0
        traffic.publish(start + dur + 5, g.aircraft, g.buses)
        x = synthesize_clip(g.world, traffic, hider, start, dur, g.c, seed=seed * 100 + k)
        ctx = Context(grid=g.grid, world=g.world, aircraft=g.aircraft, buses=g.buses, clip_start=start,
                      clip_duration=dur, speed_of_sound=g.c, weather={"temperature_c": 10.0, "rain_mm": 0, "wind_kmh": 8})
        res = analyse(x, config.ANALYSIS_SR, ctx, g.filter, use_speech_model=False)
        r = Round(index=k + 1, reason=reason, t_start=start, duration=dur, status="done", t_reveal=start + dur + 5,
                  result=res)
        tr = g.truth_at(start + dur / 2)
        r.truth = tr
        r.error_m = round(haversine_m(res["best_lat"], res["best_lon"], tr[0], tr[1]), 0)
        g.rounds.append(r)
        t = start + dur
    g.status = "ended"
    g.winner = "simulation"
    g.end_reason = "instant simulation finished"
    # true path for the debrief
    ts = np.arange(t0, t + 1, 10.0)
    px, py = hider.pos(ts)
    plat, plon = g.frame.to_latlon(px, py)
    return {"game": g, "path": [[float(a), float(b), float(tt)] for a, b, tt in zip(plat, plon, ts)]}
