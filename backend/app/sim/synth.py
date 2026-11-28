"""Demo mode: a synthetic town, synthetic live traffic, a simulated hider, and physically
simulated audio (sound delay, 1/r spreading and Doppler). The real analysis pipeline runs on it,
so the demo exercises exactly the code a real game uses."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt

from ..config import ANALYSIS_SR
from ..feeds.tracks import Sample, TrackStore
from ..world import World


# ------------------------------------------------------------------ world
def synthetic_world(radius_m: float, seed: int = 7) -> World:
    rng = np.random.default_rng(seed)
    R = radius_m
    w = World(source="synthetic")
    # A meandering river crossing the zone west-east, north of centre.
    xs = np.linspace(-1.3 * R, 1.3 * R, 60)
    w.add_line("water", np.column_stack([xs, 0.25 * R + 0.12 * R * np.sin(xs / (0.35 * R))]))
    w.add_point("weir", -0.3 * R, 0.25 * R + 0.12 * R * math.sin(-0.3 / 0.35))
    w.add_point("fountain", 0.05 * R, -0.08 * R)
    # Main roads: one N-S, one E-W, one diagonal.
    w.add_line("major_road", np.array([[-0.2 * R, -1.3 * R], [-0.15 * R, 1.3 * R]]))
    w.add_line("major_road", np.array([[-1.3 * R, -0.35 * R], [1.3 * R, -0.3 * R]]))
    w.add_line("major_road", np.array([[0.1 * R, 0.0], [1.3 * R, 1.0 * R]]))
    # Railway on the east side.
    w.add_line("railway", np.array([[0.75 * R, -1.3 * R], [0.8 * R, 1.3 * R]]))
    w.add_point("level_crossing", 0.776 * R, -0.32 * R)
    # Signal crossings at junctions and along roads.
    for (x, y) in [(-0.19 * R, -0.34 * R), (-0.17 * R, 0.4 * R), (0.4 * R, -0.32 * R), (-0.6 * R, -0.34 * R),
                   (0.45 * R, 0.3 * R)]:
        w.add_point("signal_crossing", x, y)
    # Churches.
    for (x, y) in [(0.0, 0.05 * R), (-0.65 * R, 0.6 * R), (0.55 * R, -0.7 * R)]:
        w.add_point("church", x, y)
    # A park in the south-west.
    park = np.array([[-0.9 * R, -0.95 * R], [-0.35 * R, -0.95 * R], [-0.35 * R, -0.5 * R], [-0.9 * R, -0.5 * R],
                     [-0.9 * R, -0.95 * R]])
    w.add_line("green_edge", park)
    for _ in range(30):
        w.add_point("green", rng.uniform(-0.9, -0.35) * R, rng.uniform(-0.95, -0.5) * R)
    w.add_point("substation", 0.3 * R, 0.7 * R)
    # Shops/pubs clustered near the centre ("market"), buildings denser near centre.
    for _ in range(60):
        w.add_point("social", rng.normal(0.05 * R, 0.12 * R), rng.normal(-0.1 * R, 0.1 * R))
    for _ in range(700):
        r = abs(rng.normal(0, 0.45 * R))
        a = rng.uniform(0, 2 * np.pi)
        w.add_point("building", r * math.cos(a), r * math.sin(a))
    w.names = [("market square", 0.05 * R, -0.1 * R), ("station road", 0.7 * R, 0.0), ("riverside", 0.0, 0.25 * R),
               ("st mary's church", 0.0, 0.05 * R)]
    w.notes.append("synthetic demo town")
    return w


# ------------------------------------------------------------------ traffic
class SyntheticTraffic:
    """Deterministic planes and buses. `publish(t)` writes ADS-B-like / bus-feed-like samples
    up to time t into the stores (planes every 10 s, buses every 20 s), like the real feeds."""

    def __init__(self, radius_m: float, t_start: float, seed: int = 3, plane_every_s: float = 150.0):
        rng = np.random.default_rng(seed)
        self.R = radius_m
        self.flights = []
        t = t_start + 40.0
        k = 0
        while t < t_start + 6 * 3600:
            hdg = rng.uniform(0, 2 * np.pi)
            off = rng.uniform(-0.8, 0.8) * radius_m
            v = rng.uniform(60, 80)
            alt = rng.uniform(350, 900)
            # Closest approach to the zone centre at time t.
            ux, uy = math.sin(hdg), math.cos(hdg)
            px, py = -uy * off, ux * off
            self.flights.append({"id": f"sim{k:03d}", "label": f"SIM{100 + k}", "t_cpa": t, "p": (px, py),
                                 "u": (ux, uy), "v": v, "alt": alt})
            k += 1
            t += plane_every_s * rng.uniform(0.7, 1.3)
        self.bus_routes = [np.array([[-0.2 * radius_m, -1.3 * radius_m], [-0.15 * radius_m, 1.3 * radius_m]]),
                           np.array([[-1.3 * radius_m, -0.35 * radius_m], [1.3 * radius_m, -0.3 * radius_m]])]
        self.bus_period = 120.0
        self.bus_speed = 7.0
        self.t_start = t_start
        self._published_until = t_start - 300

    def plane_pos(self, f, t):
        s = (t - f["t_cpa"]) * f["v"]
        return f["p"][0] + f["u"][0] * s, f["p"][1] + f["u"][1] * s, f["alt"]

    def bus_positions(self, t):
        out = []
        for ri, route in enumerate(self.bus_routes):
            a, b = route[0], route[1]
            L = float(np.linalg.norm(b - a))
            for direction in (0, 1):
                for k in range(-3, 40):
                    t0 = self.t_start + k * self.bus_period + direction * self.bus_period / 2 + ri * 30
                    s = (t - t0) * self.bus_speed
                    if 0 <= s <= L:
                        frac = s / L if direction == 0 else 1 - s / L
                        p = a + (b - a) * frac
                        out.append((f"bus{ri}{direction}{k}", f"Bus {ri + 1}{'AB'[direction]}", float(p[0]), float(p[1])))
        return out

    def publish(self, t_now: float, aircraft: TrackStore, buses: TrackStore):
        t = math.floor(max(self._published_until, t_now - 300) / 10) * 10 + 10
        while t <= t_now:
            for f in self.flights:
                if abs(t - f["t_cpa"]) < 300:
                    x, y, z = self.plane_pos(f, t)
                    aircraft.add_sample(f["id"], Sample(t=t, x=x, y=y, z=z, vx=f["u"][0] * f["v"], vy=f["u"][1] * f["v"]),
                                        label=f["label"])
            if int(t) % 20 == 0:
                for bid, label, x, y in self.bus_positions(t):
                    buses.add_sample(bid, Sample(t=t, x=x, y=y, z=0.0), label=label)
            t += 10
        self._published_until = t_now


# ------------------------------------------------------------------ hider
class SimHider:
    """Random-waypoint walker inside the zone, ~1.2 m/s, pausing sometimes."""

    def __init__(self, radius_m: float, t0: float, seed: int = 11):
        self.rng = np.random.default_rng(seed)
        self.R = radius_m
        self.path = [(t0, 0.0, 0.0)]
        self._extend(t0 + 4 * 3600)

    def _extend(self, until):
        t, x, y = self.path[-1]
        while t < until:
            r = self.R * 0.85 * math.sqrt(self.rng.uniform())
            a = self.rng.uniform(0, 2 * math.pi)
            nx, ny = r * math.cos(a), r * math.sin(a)
            d = math.hypot(nx - x, ny - y)
            t += d / self.rng.uniform(1.0, 1.4)
            self.path.append((t, nx, ny))
            if self.rng.uniform() < 0.3:
                t += self.rng.uniform(20, 120)
                self.path.append((t, nx, ny))
            x, y = nx, ny

    def pos(self, t):
        ts = np.array([p[0] for p in self.path])
        xs = np.array([p[1] for p in self.path])
        ys = np.array([p[2] for p in self.path])
        t = np.asarray(t, dtype=float)
        return np.interp(t, ts, xs), np.interp(t, ts, ys)


# ------------------------------------------------------------------ audio
def _noise(n, rng, lo=None, hi=None, sr=ANALYSIS_SR):
    x = rng.standard_normal(n)
    if lo or hi:
        if lo and hi:
            sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
        elif hi:
            sos = butter(4, hi, btype="low", fs=sr, output="sos")
        else:
            sos = butter(4, lo, btype="high", fs=sr, output="sos")
        x = sosfilt(sos, x)
    return x / (np.std(x) + 1e-9)


def _db(v):
    return 10 ** (v / 20)


def _moving_source(t_rx, hx, hy, pos_fn, c):
    """Emission times and ranges for a moving source heard at (hx(t), hy(t))."""
    te = t_rx.copy()
    for _ in range(4):
        sx, sy, sz = pos_fn(te)
        r = np.sqrt((sx - hx) ** 2 + (sy - hy) ** 2 + sz ** 2)
        te = t_rx - r / c
    return te, r


def synthesize_clip(world: World, traffic: SyntheticTraffic, hider: SimHider, t0: float, dur: float,
                    c: float = 340.0, seed: int = 0) -> np.ndarray:
    sr = ANALYSIS_SR
    n = int(dur * sr)
    rng = np.random.default_rng(seed)
    t = t0 + np.arange(n) / sr
    hx, hy = hider.pos(t)
    mx, my = float(np.mean(hx)), float(np.mean(hy))

    def dist(kind):
        pts = world.sample_points(kind)
        if len(pts) == 0:
            return 1e9
        return float(np.min(np.hypot(pts[:, 0] - mx, pts[:, 1] - my)))

    out = _db(-62) * _noise(n, rng, hi=6000)                                       # ambient floor
    # Road noise: decays with distance to the nearest major road.
    d_road = max(8.0, dist("major_road"))
    road_db = -26 - 18 * math.log10(d_road / 8.0)
    mod = 1 + 0.3 * np.sin(2 * np.pi * t / rng.uniform(5, 11))
    out += _db(road_db) * _noise(n, rng, 40, 1200) * mod
    # Water.
    d_w = min(dist("water"), dist("weir") * 0.6, dist("fountain") * 0.8)
    if d_w < 150:
        out += _db(-24 - 22 * math.log10(max(d_w, 4) / 4)) * _noise(n, rng, 900, 6500)
    # Crossing beeps (pulsed 2.6 kHz tone at ~8 Hz), for a 10 s burst.
    d_x = dist("signal_crossing")
    if d_x < 70:
        s0 = rng.uniform(0, max(0.1, dur - 12))
        on = (t - t0 >= s0) & (t - t0 <= s0 + 10) & ((np.floor((t - t0) * 8) % 2) == 0)
        out += _db(-20 - 20 * math.log10(max(d_x, 5) / 5)) * np.sin(2 * np.pi * 2600 * t) * on
    # Church bells (if within earshot): strikes every 2.2 s with slow decay, delayed by distance.
    d_c = dist("church")
    if d_c < 900 and rng.uniform() < 0.8:
        start = rng.uniform(0, max(0.1, dur - 15)) + d_c / c
        partials = np.array([0.5, 1.0, 1.19, 1.5, 2.0, 2.52, 3.0]) * rng.uniform(420, 560)
        amp = _db(-14) * 30.0 / max(d_c, 30.0)
        for k in range(int(rng.integers(4, 8))):
            ts = start + 2.2 * k
            m = (t - t0) >= ts
            tt = (t - t0 - ts)[m]
            env = np.exp(-tt / 2.2)
            out[m] += amp * env * sum(np.sin(2 * np.pi * f * tt) / (i + 1) for i, f in enumerate(partials))
    # Birds near green areas or water.
    d_g = min(dist("green"), dist("green_edge"), dist("water") + 60)
    if d_g < 200:
        rate = 30 * (1 - d_g / 200)
        for _ in range(rng.poisson(rate * dur / 60)):
            s = rng.uniform(0, dur - 0.2)
            L = int(rng.uniform(0.05, 0.15) * sr)
            i0 = int(s * sr)
            f1, f2 = rng.uniform(3000, 6000), rng.uniform(3000, 7000)
            tt = np.arange(L) / sr
            ph = 2 * np.pi * (f1 * tt + (f2 - f1) * tt ** 2 / (2 * tt[-1]))
            out[i0:i0 + L] += _db(-24) * np.sin(ph) * np.hanning(L)
    # Crowd chatter near shops.
    pts = world.sample_points("social")
    if len(pts):
        dens = int(np.sum(np.hypot(pts[:, 0] - mx, pts[:, 1] - my) < 80))
        if dens >= 3:
            syl = (np.sin(2 * np.pi * 4.5 * t + rng.uniform(0, 6)) > 0.2).astype(float)
            syl = np.convolve(syl, np.hanning(400) / 200, mode="same")
            out += _db(-34 + min(10, dens)) * _noise(n, rng, 300, 3000) * syl
    # Transformer buzz near substation.
    if dist("substation") < 60:
        enf = 50 + 0.02 * np.sin(2 * np.pi * t / 40)
        out += _db(-40) * np.sin(2 * np.pi * 2 * np.cumsum(enf) / sr)

    # Aircraft: physically simulated (emission time, 1/r, Doppler via phase = f0 * emission time).
    for f in traffic.flights:
        if abs(f["t_cpa"] - (t0 + dur / 2)) > dur / 2 + 120:
            continue

        def pos_fn(te, f=f):
            s = (te - f["t_cpa"]) * f["v"]
            return f["p"][0] + f["u"][0] * s, f["p"][1] + f["u"][1] * s, np.full_like(te, f["alt"])

        te, r = _moving_source(t, hx, hy, pos_fn, c)
        if r.min() > 6000:
            continue
        amp = _db(-8) * 300.0 / r
        f0 = 190.0 + (hash(f["id"]) % 60)
        tone = sum(np.sin(2 * np.pi * k * f0 * te) / k for k in (1, 2, 3))
        roar = _noise(n, rng, 60, 2500)
        out += amp * (0.6 * tone + 0.8 * roar)

    # Buses: low engine harmonics + noise, 1/r.
    bus_ids = {}
    for tt_ in np.arange(t0, t0 + dur, 2.0):
        for bid, label, bx, by in traffic.bus_positions(tt_):
            if math.hypot(bx - mx, by - my) < 120:
                bus_ids[bid] = True
    for bid in bus_ids:
        def pos_fn(te, bid=bid):
            xs = np.zeros_like(te)
            ys = np.zeros_like(te)
            grid_t = np.arange(te.min() - 2, te.max() + 2, 0.5)
            bx_s, by_s = [], []
            for g in grid_t:
                p = [b for b in traffic.bus_positions(g) if b[0] == bid]
                bx_s.append(p[0][2] if p else np.nan)
                by_s.append(p[0][3] if p else np.nan)
            bx_s, by_s = np.array(bx_s), np.array(by_s)
            ok = ~np.isnan(bx_s)
            if ok.sum() < 2:
                return np.full_like(te, 1e6), np.full_like(te, 1e6), np.zeros_like(te)
            xs = np.interp(te, grid_t[ok], bx_s[ok], left=1e6, right=1e6)
            ys = np.interp(te, grid_t[ok], by_s[ok], left=1e6, right=1e6)
            return xs, ys, np.full_like(te, 1.5)

        te, r = _moving_source(t, hx, hy, pos_fn, c)
        amp = _db(-10) * 10.0 / np.maximum(r, 4.0)
        eng = sum(np.sin(2 * np.pi * k * 38 * te) / k for k in range(1, 6))
        out += amp * (0.7 * eng + _noise(n, rng, 40, 700))

    peak = np.max(np.abs(out))
    if peak > 0.95:
        out *= 0.95 / peak
    return out.astype(np.float32)
