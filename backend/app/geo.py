"""Geometry helpers: a local metric frame around the play zone and the analysis grid."""
from __future__ import annotations

import math

import numpy as np

EARTH_R = 6371000.0


class LocalFrame:
    """Equirectangular projection around (lat0, lon0). Accurate to <0.1% over a few km."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = lat0
        self.lon0 = lon0
        self.ky = math.pi / 180.0 * EARTH_R
        self.kx = math.cos(math.radians(lat0)) * self.ky

    def to_xy(self, lat, lon):
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        return (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky

    def to_latlon(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return self.lat0 + y / self.ky, self.lon0 + x / self.kx


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(min(1.0, a)))


class Grid:
    """Square grid of cells covering a circular play zone, in local metres."""

    def __init__(self, frame: LocalFrame, radius_m: float, cell_m: float = 30.0):
        self.frame = frame
        self.radius_m = radius_m
        self.cell_m = cell_m
        n = int(math.ceil(2 * radius_m / cell_m)) + 1
        coords = (np.arange(n) - (n - 1) / 2.0) * cell_m
        self.n = n
        self.coords = coords
        self.X, self.Y = np.meshgrid(coords, coords)  # rows = y (south->north), cols = x
        self.mask = (self.X ** 2 + self.Y ** 2) <= radius_m ** 2
        self.LAT, self.LON = frame.to_latlon(self.X, self.Y)

    @property
    def shape(self):
        return self.X.shape

    def bbox(self, margin_m: float = 0.0):
        r = self.radius_m + margin_m
        s, w = self.frame.to_latlon(-r, -r)
        nn, e = self.frame.to_latlon(r, r)
        return float(s), float(w), float(nn), float(e)

    def nearest_index(self, x: float, y: float):
        i = int(np.clip(round(y / self.cell_m + (self.n - 1) / 2.0), 0, self.n - 1))
        j = int(np.clip(round(x / self.cell_m + (self.n - 1) / 2.0), 0, self.n - 1))
        return i, j
