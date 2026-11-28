"""Time-stamped position tracks of moving things (aircraft, buses), in local metres."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    t: float          # unix seconds the position applies to
    x: float
    y: float
    z: float          # height above ground (m); 0 for ground vehicles
    vx: float = 0.0   # m/s east
    vy: float = 0.0   # m/s north


@dataclass
class Track:
    id: str
    kind: str                     # "aircraft" | "bus"
    label: str = ""
    samples: list = field(default_factory=list)

    def add(self, s: Sample):
        if self.samples and abs(self.samples[-1].t - s.t) < 1e-6:
            self.samples[-1] = s
            return
        self.samples.append(s)
        self.samples.sort(key=lambda q: q.t)

    def position(self, t: np.ndarray, max_extrap_s: float = 150.0):
        """Positions at times t (array). Linear interpolation between samples,
        velocity extrapolation up to max_extrap_s beyond the ends. NaN outside."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        ts = np.array([s.t for s in self.samples])
        xs = np.array([s.x for s in self.samples])
        ys = np.array([s.y for s in self.samples])
        zs = np.array([s.z for s in self.samples])
        out = np.full((len(t), 3), np.nan)
        if len(ts) == 0:
            return out
        if len(ts) >= 2:
            inside = (t >= ts[0]) & (t <= ts[-1])
            out[inside, 0] = np.interp(t[inside], ts, xs)
            out[inside, 1] = np.interp(t[inside], ts, ys)
            out[inside, 2] = np.interp(t[inside], ts, zs)
        first, last = self.samples[0], self.samples[-1]
        after = (t > last.t) & (t - last.t <= max_extrap_s)
        dt = t[after] - last.t
        out[after] = np.column_stack([last.x + last.vx * dt, last.y + last.vy * dt, np.full(len(dt), last.z)])
        before = (t < first.t) & (first.t - t <= max_extrap_s)
        dt = t[before] - first.t
        out[before] = np.column_stack([first.x + first.vx * dt, first.y + first.vy * dt, np.full(len(dt), first.z)])
        if len(ts) == 1:
            exact = np.abs(t - first.t) < 1e-9
            out[exact] = [first.x, first.y, first.z]
        return out

    def speed_at(self, t: float) -> float:
        if not self.samples:
            return 0.0
        s = min(self.samples, key=lambda q: abs(q.t - t))
        v = float(np.hypot(s.vx, s.vy))
        if v > 0.1:
            return v
        p = self.position(np.array([t - 5, t + 5]))
        if np.isnan(p).any():
            return 0.0
        return float(np.hypot(*(p[1, :2] - p[0, :2])) / 10.0)


class TrackStore:
    """Thread-safe collection of tracks."""

    def __init__(self, kind: str):
        self.kind = kind
        self._tracks: dict[str, Track] = {}
        self._lock = threading.Lock()
        self.last_update: float = 0.0
        self.status: str = "not started"

    def add_sample(self, track_id: str, sample: Sample, label: str = ""):
        with self._lock:
            tr = self._tracks.get(track_id)
            if tr is None:
                tr = Track(id=track_id, kind=self.kind, label=label)
                self._tracks[track_id] = tr
            if label:
                tr.label = label
            tr.add(sample)
            self.last_update = max(self.last_update, sample.t)

    def tracks(self) -> list[Track]:
        with self._lock:
            return [Track(id=t.id, kind=t.kind, label=t.label, samples=list(t.samples)) for t in self._tracks.values()]

    def tracks_overlapping(self, t0: float, t1: float, margin: float = 150.0) -> list[Track]:
        return [tr for tr in self.tracks()
                if tr.samples and tr.samples[0].t - margin <= t1 and tr.samples[-1].t + margin >= t0]

    def prune(self, older_than: float):
        with self._lock:
            for k in list(self._tracks):
                tr = self._tracks[k]
                tr.samples = [s for s in tr.samples if s.t >= older_than]
                if not tr.samples:
                    del self._tracks[k]

    def snapshot(self, t: float, frame) -> list[dict]:
        """Current positions (lat/lon) for display."""
        out = []
        for tr in self.tracks():
            p = tr.position(np.array([t]))[0]
            if np.isnan(p).any():
                continue
            lat, lon = frame.to_latlon(p[0], p[1])
            out.append({"id": tr.id, "label": tr.label, "lat": float(lat), "lon": float(lon), "alt": float(p[2])})
        return out
