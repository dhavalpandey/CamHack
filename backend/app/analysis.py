"""Clip -> detections -> cues -> updated location cloud."""
from __future__ import annotations

import logging
import time

import numpy as np

from .audio import detectors
from .cues import Context, all_cues
from .fusion import GridFilter

log = logging.getLogger("echox.analysis")


def analyse(x: np.ndarray, sr: int, ctx: Context, flt: GridFilter, use_speech_model: bool = True) -> dict:
    t_begin = time.time()
    det = detectors.run_all(x, sr, with_speech_model=use_speech_model)
    cues = all_cues(det, ctx)
    mid = ctx.clip_start + ctx.clip_duration / 2
    flt.predict(mid)
    prior_best = flt.best()
    factors = [(c.alpha, c.likelihood) for c in cues if c.likelihood is not None and c.alpha > 0.01]
    flt.update(factors)
    hotspots = flt.hotspots()
    bx, by = flt.best()
    if hotspots:            # the best guess is the place holding the most probability, not just the peak cell
        bx, by = (float(v) for v in ctx.grid.frame.to_xy(hotspots[0]["lat"], hotspots[0]["lon"]))
    lat, lon = ctx.grid.frame.to_latlon(bx, by)
    cues_sorted = sorted(cues, key=lambda c: (c.likelihood is None, -c.alpha))
    return {
        "best_xy": (bx, by),
        "best_lat": float(lat),
        "best_lon": float(lon),
        "radius50_m": round(flt.radius_containing(0.5), 0),
        "radius80_m": round(flt.radius_containing(0.8), 0),
        "hotspots": hotspots,
        "prior_best_xy": prior_best,
        "cues": [c.public() for c in cues_sorted],
        "spatial_cues_used": len(factors),
        "detections": _slim(det),
        "analysis_s": round(time.time() - t_begin, 2),
    }


def _slim(det: dict) -> dict:
    """Drop bulky arrays before sending detections to the browser."""
    out = {}
    for k, v in det.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if not (isinstance(vv, list) and len(vv) > 12)}
        else:
            out[k] = v
    return out
