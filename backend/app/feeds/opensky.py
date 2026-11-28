"""Live aircraft positions from the OpenSky Network REST API.

Docs: https://openskynetwork.github.io/opensky-api/rest.html
Anonymous access works with a small daily credit allowance; set OPENSKY_CLIENT_ID and
OPENSKY_CLIENT_SECRET (OAuth2 client credentials, created on your OpenSky account page)
for more frequent polling.
"""
from __future__ import annotations

import logging
import math
import time

import httpx

from .. import config
from .tracks import Sample, TrackStore

log = logging.getLogger("echox.opensky")

API = "https://opensky-network.org/api/states/all"
TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"


class OpenSkyClient:
    def __init__(self):
        self._token: str | None = None
        self._token_exp = 0.0

    @property
    def authenticated(self) -> bool:
        return bool(config.OPENSKY_CLIENT_ID and config.OPENSKY_CLIENT_SECRET)

    @property
    def poll_interval_s(self) -> float:
        # Anonymous accounts get roughly 400 credits/day; one small-area poll costs 1 credit.
        return 15.0 if self.authenticated else 90.0

    def _headers(self) -> dict:
        if not self.authenticated:
            return {}
        if not self._token or time.time() > self._token_exp - 60:
            r = httpx.post(TOKEN_URL, data={
                "grant_type": "client_credentials",
                "client_id": config.OPENSKY_CLIENT_ID,
                "client_secret": config.OPENSKY_CLIENT_SECRET,
            }, timeout=config.HTTP_TIMEOUT_S)
            r.raise_for_status()
            js = r.json()
            self._token = js["access_token"]
            self._token_exp = time.time() + float(js.get("expires_in", 1800))
        return {"Authorization": f"Bearer {self._token}"}

    def fetch_states(self, bbox, at: float | None = None) -> list:
        """Current state vectors, or (authenticated accounts only, up to 1 h back) those at time `at`."""
        s, w, n, e = bbox
        params = {"lamin": s, "lomin": w, "lamax": n, "lomax": e}
        if at is not None:
            params["time"] = int(at)
        r = httpx.get(API, params=params, headers=self._headers(), timeout=config.HTTP_TIMEOUT_S)
        r.raise_for_status()
        return r.json().get("states") or []


def ingest_states(states: list, store: TrackStore, frame, ground_elev_m: float = 0.0) -> int:
    """Convert OpenSky state vectors into track samples. Returns number ingested.

    State vector indices: 0 icao24, 1 callsign, 3 time_position, 4 last_contact, 5 lon, 6 lat,
    7 baro_altitude, 8 on_ground, 9 velocity, 10 true_track, 13 geo_altitude.
    """
    n = 0
    for st in states:
        try:
            lon, lat = st[5], st[6]
            if lon is None or lat is None or st[8]:
                continue
            alt = st[13] if st[13] is not None else st[7]
            if alt is None:
                continue
            t = st[3] or st[4]
            v = st[9] or 0.0
            hdg = math.radians(st[10] or 0.0)
            x, y = frame.to_xy(lat, lon)
            store.add_sample(st[0], Sample(t=float(t), x=float(x), y=float(y), z=max(0.0, float(alt) - ground_elev_m),
                                           vx=v * math.sin(hdg), vy=v * math.cos(hdg)),
                             label=(st[1] or st[0]).strip())
            n += 1
        except (IndexError, TypeError, ValueError):
            continue
    return n
