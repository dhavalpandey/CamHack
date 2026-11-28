"""Turn detector outputs + public data into likelihood maps over the play-zone grid.

Each cue returns a Cue with `likelihood` (grid-shaped, values in [0, 1]) and a strength `alpha`
(= base weight x detector confidence). Fusion multiplies (1 - alpha) + alpha * likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .feeds.tracks import TrackStore
from .geo import Grid
from .world import World


@dataclass
class Cue:
    key: str
    label: str
    tier: str                       # "A" moving source, "B" map feature, "C" check
    confidence: float
    weight: float
    likelihood: np.ndarray | None   # None = informational only
    explanation: str
    data: dict = field(default_factory=dict)

    @property
    def alpha(self) -> float:
        return float(np.clip(self.weight * self.confidence, 0.0, 0.99))

    def public(self) -> dict:
        return {"key": self.key, "label": self.label, "tier": self.tier, "confidence": round(self.confidence, 2),
                "strength": round(self.alpha, 2), "explanation": self.explanation, "spatial": self.likelihood is not None,
                "data": self.data}


@dataclass
class Context:
    grid: Grid
    world: World
    aircraft: TrackStore
    buses: TrackStore
    clip_start: float           # unix seconds of the first sample
    clip_duration: float
    speed_of_sound: float = 343.0
    weather: dict | None = None
    grid_freq: list | None = None


def _gauss(d, sigma):
    return np.exp(-0.5 * (d / sigma) ** 2)


# ------------------------------------------------------------------ Tier A: aircraft
def _aircraft_forward(track, grid: Grid, t_rx: np.ndarray, c: float):
    """For every grid cell and reception time, solve the emission time and return
    (slant range r [cells x times], radial closing speed [cells x times]) using the ADS-B track."""
    cx = grid.X[grid.mask][:, None]
    cy = grid.Y[grid.mask][:, None]
    te = np.broadcast_to(t_rx[None, :], (cx.shape[0], len(t_rx))).astype(float)

    def rng(te_):
        p = track.position(te_.ravel()).reshape(te_.shape + (3,))
        return np.sqrt((p[..., 0] - cx) ** 2 + (p[..., 1] - cy) ** 2 + p[..., 2] ** 2)

    r = rng(te)
    for _ in range(3):
        te = t_rx[None, :] - r / c
        r = rng(te)
    dr = (rng(te + 0.5) - rng(te - 0.5))       # metres per second of emission time
    closing = -dr                                # positive when approaching
    return r, closing


def cue_aircraft(det: dict, ctx: Context) -> Cue:
    conf = float(det.get("confidence", 0.0))
    t0, t1 = ctx.clip_start, ctx.clip_start + ctx.clip_duration
    tracks = [tr for tr in ctx.aircraft.tracks_overlapping(t0 - 60, t1 + 60) if tr.samples]
    grid = ctx.grid
    c = ctx.speed_of_sound
    if not tracks:
        return Cue("aircraft", "Plane vs live flight tracks", "A", 0.0, 1.0, None,
                   "no aircraft tracks available for this time", {"aircraft_considered": 0})

    best = np.zeros(grid.mask.sum())
    best_label = None
    best_score = -1
    inaudible_low = np.zeros(grid.mask.sum(), dtype=bool)
    t_env = np.arange(t0, t1, 0.5)
    tp_abs = t0 + float(det.get("peak_time_s", 0.0))
    p_t = np.array(det.get("pitch_times_s", [])) + t0
    p_f = np.array(det.get("pitch_hz", []))
    if len(p_t) > 60:
        sel = np.linspace(0, len(p_t) - 1, 60).astype(int)
        p_t, p_f = p_t[sel], p_f[sel]

    for tr in tracks:
        pos = tr.position(t_env)
        if np.isnan(pos).all():
            continue
        r_env, _ = _aircraft_forward(tr, grid, t_env, c)
        r_env = np.where(np.isnan(r_env), np.inf, r_env)
        rmin = r_env.min(axis=1)
        inaudible_low |= rmin < 700
        if conf < 0.15:
            continue
        t_pred = t_env[np.argmin(r_env, axis=1)]
        audible = rmin < 6000
        has_pitch = len(p_t) >= 8
        # 1) loudest moment should roughly match. Loudness peaks are noisy outdoors, so this is a
        #    loose constraint when a pitch track exists (the Doppler curve carries the timing too).
        score = _gauss(t_pred - tp_abs, 8.0 if has_pitch else 3.0) * audible
        # Peak at the clip edge means the true closest approach may be outside: soften.
        if t_pred.size and (det.get("peak_time_s", 0) < 2 or det.get("peak_time_s", 0) > ctx.clip_duration - 2):
            score = 0.3 + 0.7 * score
        # 2) Doppler curve shape must match: its timing gives when the plane was closest,
        #    its steepness gives how far the listener was from the flight path.
        if has_pitch:
            r_p, closing = _aircraft_forward(tr, grid, p_t, c)
            ratio = c / np.clip(c - closing, 1.0, None)          # received / emitted frequency
            valid = ~np.isnan(ratio)
            logres = np.log(p_f[None, :]) - np.log(np.where(valid, ratio, 1.0))
            n_ok = valid.sum(axis=1).clip(1)
            mean = np.where(valid, logres, 0).sum(axis=1) / n_ok
            var = (np.where(valid, (logres - mean[:, None]) ** 2, 0).sum(axis=1)) / n_ok
            score = score * np.exp(-0.5 * var / (0.006 ** 2))
        total = float(score.max()) if score.size else 0.0
        best = np.maximum(best, score)
        if total > best_score:
            best_score, best_label = total, tr.label or tr.id

    lik = np.zeros(grid.shape)
    if conf >= 0.15:
        flat = best / (best.max() + 1e-12)
        lik[grid.mask] = flat
        expl = (f"{det.get('explanation', '')}; best match {best_label}" if best_score > 0.05
                else f"{det.get('explanation', '')}; no tracked aircraft fits")
        if best_score <= 0.05:
            return Cue("aircraft", "Plane vs live flight tracks", "A", conf * 0.2, 1.0, None, expl,
                       {"aircraft_considered": len(tracks)})
        return Cue("aircraft", "Plane vs live flight tracks", "A", conf, 1.0, lik, expl,
                   {"aircraft_considered": len(tracks), "matched": best_label})
    # Negative evidence: a low plane passed close to these cells but nothing was heard.
    if inaudible_low.any():
        lik[grid.mask] = np.where(inaudible_low, 0.35, 1.0)
        return Cue("aircraft_absent", "Plane expected but not heard", "A", 0.6, 0.6, lik,
                   "a low aircraft passed nearby but the clip has no plane: unlikely to be under its path",
                   {"aircraft_considered": len(tracks)})
    return Cue("aircraft", "Plane vs live flight tracks", "A", 0.0, 1.0, None,
               "no plane heard", {"aircraft_considered": len(tracks)})


# ------------------------------------------------------------------ Tier A: buses
def cue_buses(det: dict, ctx: Context) -> Cue:
    events = det.get("events", [])
    grid = ctx.grid
    tracks = ctx.buses.tracks_overlapping(ctx.clip_start - 120, ctx.clip_start + ctx.clip_duration + 120)
    if not events:
        return Cue("bus", "Bus passing vs live bus positions", "A", 0.0, 0.7, None, "no close vehicle passes", {})
    if not tracks:
        return Cue("bus", "Bus passing vs live bus positions", "A", 0.0, 0.7, None,
                   det.get("explanation", "") + "; no live bus data (set BODS_API_KEY)", {})
    lik = np.ones(grid.shape)
    matched = []
    for ev in events:
        te = ctx.clip_start + ev["time_s"]
        m = np.zeros(grid.shape)
        for tr in tracks:
            p = tr.position(np.array([te]), max_extrap_s=60)[0]
            if np.isnan(p).any():
                continue
            age = min(abs(s.t - te) for s in tr.samples)
            sigma = min(250.0, 35.0 + 6.0 * age)
            d = np.hypot(grid.X - p[0], grid.Y - p[1])
            m = np.maximum(m, _gauss(d, sigma))
            if np.hypot(p[0], p[1]) < grid.radius_m + 300:
                matched.append(tr.label or tr.id)
        a = 0.7 * ev.get("heavy", 0.5)
        lik *= (1 - a) + a * m
    lik = lik / (lik.max() + 1e-12)
    conf = float(det.get("confidence", 0.0))
    return Cue("bus", "Bus passing vs live bus positions", "A", conf, 0.7, lik,
               det.get("explanation", "") + (f"; buses nearby then: {', '.join(sorted(set(matched))[:3])}" if matched else ""),
               {"buses_considered": len(tracks)})


# ------------------------------------------------------------------ Tier B: map features
def _feature_cue(key, label, det, ctx, kind_list, sigma, weight, mode="gauss", missing_note=""):
    conf = float(det.get("confidence", 0.0))
    grid, world = ctx.grid, ctx.world
    dists = [world.distance_map(k, grid) for k in kind_list if world.has(k)]
    if not dists:
        return Cue(key, label, "B", conf, weight, None,
                   det.get("explanation", "") + (f"; {missing_note}" if missing_note else "; no matching map features"), {})
    d = np.minimum.reduce(dists)
    lik = _gauss(d, sigma) if mode == "gauss" else np.exp(-d / sigma)
    return Cue(key, label, "B", conf, weight, lik, det.get("explanation", ""), {})


def cue_crossing(det, ctx):
    return _feature_cue("crossing", "Crossing beeps vs signal crossings", det, ctx, ["signal_crossing"], 45, 0.99)


def cue_bells(det, ctx):
    c = _feature_cue("bells", "Bells vs churches", det, ctx, ["church"], 350, 0.45, mode="exp")
    if det.get("strikes"):
        c.data["strikes"] = det["strikes"]
    return c


def cue_water(det, ctx):
    return _feature_cue("water", "Running water vs rivers/fountains", det, ctx, ["water", "weir", "fountain"], 70, 0.75)


def cue_birds(det, ctx):
    return _feature_cue("birds", "Birdsong vs parks and water", det, ctx, ["green", "green_edge", "water"], 120, 0.3,
                        mode="exp")


def cue_rail(det, ctx):
    return _feature_cue("rail", "Rumble vs railway lines", det, ctx, ["railway"], 180, 0.4, mode="exp")


def cue_speech(det, ctx):
    conf = float(det.get("confidence", 0.0))
    grid, world = ctx.grid, ctx.world
    if not world.has("social"):
        return Cue("crowd", "Voices vs shops/pubs/markets", "B", conf, 0.3, None, det.get("explanation", ""), {})
    dens = world.density_map("social", grid, 80)
    lik = 0.15 + 0.85 * np.clip(dens / max(3.0, np.percentile(dens[grid.mask], 95)), 0, 1)
    return Cue("crowd", "Voices vs shops/pubs/markets", "B", conf, 0.3, lik, det.get("explanation", ""), {})


def cue_names(transcript: dict | None, ctx) -> Cue | None:
    if not transcript or not transcript.get("text"):
        return None
    text = transcript["text"].lower()
    hits = [(n, x, y) for (n, x, y) in ctx.world.names if len(n) >= 5 and n in text]
    if not hits:
        return Cue("names", "Spoken place names", "B", 0.2, 0.0, None,
                   f"heard: “{transcript['text'][:120]}” (no place names matched)", {})
    grid = ctx.grid
    lik = np.zeros(grid.shape)
    for _, x, y in hits:
        lik = np.maximum(lik, np.exp(-np.hypot(grid.X - x, grid.Y - y) / 120))
    return Cue("names", "Spoken place names", "B", 0.9, 0.95, lik,
               "heard place name(s): " + ", ".join(sorted({h[0] for h in hits})[:4]), {})


def cue_traffic(det, ctx):
    grid, world = ctx.grid, ctx.world
    idx = float(det.get("traffic_index", 0.5))
    if not world.has("major_road"):
        return Cue("traffic", "Road noise level vs road map", "B", 0.0, 0.35, None, det.get("explanation", ""), {})
    d = np.maximum(world.distance_map("major_road", grid), 8.0)
    expected = np.clip(1 - np.log10(d / 8.0) / np.log10(400 / 8.0), 0, 1)
    lik = _gauss(expected - idx, 0.28)
    return Cue("traffic", "Road noise level vs road map", "B", float(det.get("confidence", 0.5)), 0.35, lik,
               det.get("explanation", ""), {"traffic_index": idx})


def cue_reverb(det, ctx):
    grid, world = ctx.grid, ctx.world
    rt = det.get("rt60_s")
    if rt is None or not world.has("building"):
        return Cue("echo", "Echo vs building density", "B", 0.0, 0.25, None, det.get("explanation", ""), {})
    dens = world.density_map("building", grid, 60)
    norm = np.clip(dens / max(4.0, np.percentile(dens[grid.mask], 95)), 0, 1)
    expected = 0.25 + 0.9 * norm
    lik = _gauss(expected - rt, 0.35)
    return Cue("echo", "Echo vs building density", "B", float(det.get("confidence", 0)), 0.25, lik,
               det.get("explanation", ""), {"rt60_s": rt})


def cue_hum(det, ctx):
    conf = float(det.get("confidence", 0))
    if not det.get("transformer_like"):
        return Cue("hum_place", "Transformer buzz vs substations", "B", 0.0, 0.15, None,
                   det.get("explanation", ""), {})
    c = _feature_cue("hum_place", "Transformer buzz vs substations", det, ctx, ["substation"], 80, 0.25)
    c.confidence = conf
    return c


# ------------------------------------------------------------------ Tier C: checks
def cue_grid_frequency(det, ctx) -> Cue:
    enf = det.get("enf_mean_hz")
    if enf is None:
        return Cue("grid", "Mains hum vs national grid frequency", "C", 0.0, 0.0, None, "no mains hum to check", {})
    if not ctx.grid_freq:
        return Cue("grid", "Mains hum vs national grid frequency", "C", 0.5, 0.0, None,
                   f"hum at {enf:.3f} Hz (grid data unavailable)", {"enf_mean_hz": enf})
    gf = np.mean([f for _, f in ctx.grid_freq])
    diff = abs(enf - gf)
    ok = diff < 0.03
    return Cue("grid", "Mains hum vs national grid frequency", "C", 0.8, 0.0, None,
               f"hum {enf:.3f} Hz vs grid {gf:.3f} Hz: " + ("consistent with a live recording" if ok else "mismatch: replayed or off-grid?"),
               {"enf_mean_hz": enf, "grid_mean_hz": round(float(gf), 4), "consistent": bool(ok)})


def cue_weather(det, ctx) -> Cue:
    w = ctx.weather or {}
    heard_rain = det.get("rain", 0) > 0.4
    reported_rain = (w.get("rain_mm") or w.get("precipitation_mm") or 0) > 0.1
    parts = [det.get("explanation", "")]
    if w:
        parts.append(f"forecast now: {w.get('temperature_c')}°C, rain {w.get('rain_mm')} mm, wind {w.get('wind_kmh')} km/h")
        parts.append("consistent" if heard_rain == reported_rain else "rain mismatch")
    return Cue("weather", "Wind/rain vs weather data", "C", 0.5 if w else 0.2, 0.0, None, "; ".join(p for p in parts if p),
               {"speed_of_sound": round(ctx.speed_of_sound, 1)})


def all_cues(detections: dict, ctx: Context) -> list[Cue]:
    cues = [
        cue_aircraft(detections["aircraft"], ctx),
        cue_buses(detections["vehicles"], ctx),
        cue_crossing(detections["crossing"], ctx),
        cue_bells(detections["bells"], ctx),
        cue_water(detections["water"], ctx),
        cue_birds(detections["birds"], ctx),
        cue_rail(detections["rail"], ctx),
        cue_speech(detections["speech"], ctx),
        cue_traffic(detections["traffic"], ctx),
        cue_reverb(detections["reverb"], ctx),
        cue_hum(detections["hum"], ctx),
        cue_grid_frequency(detections["hum"], ctx),
        cue_weather(detections["weather"], ctx),
    ]
    nm = cue_names(detections.get("transcript"), ctx)
    if nm:
        cues.append(nm)
    return cues
