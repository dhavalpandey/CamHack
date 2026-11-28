"""Small public feeds: weather (Open-Meteo) and GB grid frequency (Elexon Insights)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import httpx

from .. import config

log = logging.getLogger("echox.feeds")


def fetch_weather(lat: float, lon: float) -> dict:
    """Current temperature, rain and wind from Open-Meteo (free, no key)."""
    r = httpx.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,precipitation,rain,wind_speed_10m",
    }, timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    cur = r.json().get("current", {})
    return {
        "temperature_c": cur.get("temperature_2m"),
        "precipitation_mm": cur.get("precipitation"),
        "rain_mm": cur.get("rain"),
        "wind_kmh": cur.get("wind_speed_10m"),
    }


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_grid_frequency(t0: float, t1: float) -> list[tuple[float, float]]:
    """GB transmission system frequency samples (unix time, Hz) from Elexon's FREQ dataset."""
    r = httpx.get("https://data.elexon.co.uk/bmrs/api/v1/system/frequency", params={
        "from": _iso(t0), "to": _iso(t1), "format": "json",
    }, timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    js = r.json()
    rows = js.get("data", js) if isinstance(js, dict) else js
    out = []
    for row in rows or []:
        try:
            ts = datetime.fromisoformat(str(row["measurementTime"]).replace("Z", "+00:00")).timestamp()
            out.append((ts, float(row["frequency"])))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out)
