"""The map knowledge about the play zone, in local metres.

A World holds point and line features grouped by kind (water, signal crossings, churches...).
It can be built from OpenStreetMap (feeds/overpass.py) or synthetically (sim/synth_world.py).
For speed, distance-to-feature maps over the analysis grid are precomputed once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .geo import Grid

# Kinds understood by the cue scorers.
POINT_KINDS = [
    "signal_crossing", "church", "level_crossing", "substation", "fountain", "weir",
    "social", "building", "green",
]
LINE_KINDS = ["water", "major_road", "railway", "green_edge"]


def densify(line: np.ndarray, step: float = 8.0) -> np.ndarray:
    """Resample a polyline (k x 2) so consecutive points are at most `step` metres apart."""
    if len(line) < 2:
        return line
    out = [line[0]]
    for a, b in zip(line[:-1], line[1:]):
        seg = np.linalg.norm(b - a)
        k = max(1, int(np.ceil(seg / step)))
        for t in np.linspace(0, 1, k + 1)[1:]:
            out.append(a + (b - a) * t)
    return np.array(out)


@dataclass
class World:
    source: str = "empty"                     # "osm", "synthetic" or "empty"
    points: dict = field(default_factory=dict)   # kind -> (k,2) array
    lines: dict = field(default_factory=dict)    # kind -> list of (k,2) arrays
    names: list = field(default_factory=list)    # (name lowercased, x, y)
    notes: list = field(default_factory=list)
    _dist_cache: dict = field(default_factory=dict, repr=False)

    def add_point(self, kind: str, x: float, y: float):
        arr = self.points.get(kind)
        p = np.array([[x, y]], dtype=float)
        self.points[kind] = p if arr is None else np.vstack([arr, p])

    def add_line(self, kind: str, xy: np.ndarray):
        self.lines.setdefault(kind, []).append(np.asarray(xy, dtype=float))

    def sample_points(self, kind: str) -> np.ndarray:
        """All locations of a kind as points (lines densified)."""
        parts = []
        if kind in self.points and len(self.points[kind]):
            parts.append(self.points[kind])
        for ln in self.lines.get(kind, []):
            parts.append(densify(ln))
        if not parts:
            return np.zeros((0, 2))
        return np.vstack(parts)

    def has(self, kind: str) -> bool:
        return len(self.sample_points(kind)) > 0

    def distance_map(self, kind: str, grid: Grid) -> np.ndarray:
        """Distance (m) from every grid cell to the nearest feature of `kind` (inf if none)."""
        key = (kind, id(grid))
        if key in self._dist_cache:
            return self._dist_cache[key]
        pts = self.sample_points(kind)
        if len(pts) == 0:
            d = np.full(grid.shape, np.inf)
        else:
            tree = cKDTree(pts)
            q = np.column_stack([grid.X.ravel(), grid.Y.ravel()])
            d, _ = tree.query(q)
            d = d.reshape(grid.shape)
        self._dist_cache[key] = d
        return d

    def density_map(self, kind: str, grid: Grid, radius: float = 80.0) -> np.ndarray:
        """Count of features of `kind` within `radius` of each cell."""
        key = (kind, "density", radius, id(grid))
        if key in self._dist_cache:
            return self._dist_cache[key]
        pts = self.sample_points(kind)
        if len(pts) == 0:
            m = np.zeros(grid.shape)
        else:
            tree = cKDTree(pts)
            q = np.column_stack([grid.X.ravel(), grid.Y.ravel()])
            counts = np.array([len(c) for c in tree.query_ball_point(q, r=radius)], dtype=float)
            m = counts.reshape(grid.shape)
        self._dist_cache[key] = m
        return m

    def summary(self) -> dict:
        s = {k: int(len(v)) for k, v in self.points.items()}
        s.update({k: int(len(v)) for k, v in self.lines.items()})
        return {"source": self.source, "features": s, "named_places": len(self.names), "notes": self.notes}

    def to_geojson_like(self, frame) -> dict:
        """Compact map layers for the frontend (lat/lon)."""
        out = {"points": {}, "lines": {}}
        for k, arr in self.points.items():
            if k == "building":
                continue
            lat, lon = frame.to_latlon(arr[:, 0], arr[:, 1])
            out["points"][k] = [[round(float(a), 6), round(float(b), 6)] for a, b in zip(lat, lon)][:400]
        for k, lns in self.lines.items():
            conv = []
            for ln in lns[:200]:
                lat, lon = frame.to_latlon(ln[:, 0], ln[:, 1])
                conv.append([[round(float(a), 6), round(float(b), 6)] for a, b in zip(lat, lon)])
            out["lines"][k] = conv
        return out
