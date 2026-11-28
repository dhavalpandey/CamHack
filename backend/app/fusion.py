"""Grid (histogram) Bayes filter: spreads at walking speed between reveals, sharpens on each cue."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import WALK_SPEED_MS
from .geo import Grid


class GridFilter:
    def __init__(self, grid: Grid, t0: float, start_xy: tuple[float, float] | None = None, start_sigma: float = 150.0):
        self.grid = grid
        self.t = t0
        if start_xy is None:
            p = grid.mask.astype(float)
        else:
            d = np.hypot(grid.X - start_xy[0], grid.Y - start_xy[1])
            p = np.exp(-0.5 * (d / start_sigma) ** 2) * grid.mask
        self.p = p / p.sum()

    def _diffused(self, dt: float) -> np.ndarray:
        if dt <= 0:
            return self.p.copy()
        # A walker at up to WALK_SPEED_MS spreads like a disc; a Gaussian with sigma ~ 0.6 * v * dt is a fair fit.
        sigma_cells = 0.6 * WALK_SPEED_MS * dt / self.grid.cell_m
        q = gaussian_filter(self.p, sigma=sigma_cells, mode="constant") if sigma_cells > 0.05 else self.p.copy()
        q = q * self.grid.mask
        s = q.sum()
        return q / s if s > 0 else self.grid.mask / self.grid.mask.sum()

    def predict(self, t: float):
        self.p = self._diffused(t - self.t)
        self.t = max(self.t, t)

    def preview(self, t: float) -> np.ndarray:
        return self._diffused(t - self.t)

    def update(self, factors: list[tuple[float, np.ndarray]]):
        """factors: list of (alpha, likelihood grid). Posterior ∝ prior × Π((1-α) + α·L)."""
        post = self.p.copy()
        for alpha, lik in factors:
            post *= (1 - alpha) + alpha * np.clip(lik, 0, 1)
        post *= self.grid.mask
        s = post.sum()
        if s <= 0 or not np.isfinite(s):
            return  # all evidence contradicted; keep the prior
        self.p = post / s

    def best(self, p: np.ndarray | None = None) -> tuple[float, float]:
        p = self.p if p is None else p
        i, j = np.unravel_index(int(np.argmax(p)), p.shape)
        return float(self.grid.X[i, j]), float(self.grid.Y[i, j])

    def radius_containing(self, frac: float = 0.5, p: np.ndarray | None = None) -> float:
        """Radius (m) around the best cell containing `frac` of the probability."""
        p = self.p if p is None else p
        bx, by = self.best(p)
        d = np.hypot(self.grid.X - bx, self.grid.Y - by).ravel()
        order = np.argsort(d)
        c = np.cumsum(p.ravel()[order])
        k = int(np.searchsorted(c, frac))
        return float(d[order][min(k, len(order) - 1)])

    def cells_for_display(self, p: np.ndarray | None = None, max_cells: int = 900) -> list:
        p = self.p if p is None else p
        flat = p.ravel()
        if flat.max() <= 0:
            return []
        order = np.argsort(flat)[::-1][:max_cells]
        top = flat[order[0]]
        out = []
        for k in order:
            v = flat[k]
            if v < top * 0.02:
                break
            i, j = np.unravel_index(k, p.shape)
            out.append([round(float(self.grid.LAT[i, j]), 6), round(float(self.grid.LON[i, j]), 6),
                        round(float(v / top), 3)])
        return out

    def hotspots(self, p: np.ndarray | None = None, k: int = 4, merge_m: float = 120.0, min_mass: float = 0.03) -> list:
        """Separate likely places (modes) with the share of probability around each.
        A clip heard beside 'a signal crossing' is honestly 'near one of these crossings'."""
        p = (self.p if p is None else p).copy()
        g = self.grid
        out = []
        for _ in range(k):
            if p.max() <= 0:
                break
            i, j = np.unravel_index(int(np.argmax(p)), p.shape)
            d = np.hypot(g.X - g.X[i, j], g.Y - g.Y[i, j])
            near = d <= merge_m
            mass = float(p[near].sum())
            if mass < min_mass:
                break
            out.append({"lat": round(float(g.LAT[i, j]), 6), "lon": round(float(g.LON[i, j]), 6),
                        "share": round(mass, 3)})
            p[d <= 2 * merge_m] = 0
        return sorted(out, key=lambda h: -h["share"])
