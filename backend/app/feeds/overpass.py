"""Build a World from OpenStreetMap via the public Overpass API (no key needed)."""
from __future__ import annotations

import logging

import httpx
import numpy as np

from .. import config
from ..world import World

log = logging.getLogger("echox.osm")

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
CACHE_TTL_S = 7 * 24 * 3600


def _query_main(b: str) -> str:
    return f"""
[out:json][timeout:35];
(
  way["waterway"~"^(river|stream|canal|weir|drain)$"]({b});
  node["waterway"="weir"]({b});
  way["natural"="water"]({b});
  node["amenity"="fountain"]({b});
  node["highway"="crossing"]["crossing"="traffic_signals"]({b});
  node["crossing"="traffic_signals"]({b});
  node["highway"="traffic_signals"]({b});
  nwr["amenity"="place_of_worship"]({b});
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]({b});
  way["railway"~"^(rail|light_rail|tram)$"]({b});
  node["railway"="level_crossing"]({b});
  way["leisure"~"^(park|garden|nature_reserve|common)$"]({b});
  way["landuse"~"^(grass|forest|recreation_ground|meadow|village_green)$"]({b});
  nwr["power"~"^(substation|transformer)$"]({b});
);
out geom;
"""


def _query_dense(b: str) -> str:
    return f"""
[out:json][timeout:35];
(
  nwr["amenity"~"^(pub|bar|cafe|restaurant|marketplace|fast_food)$"]({b});
  nwr["shop"]({b});
  way["building"]({b});
  nwr["name"]["tourism"]({b});
  way["highway"]["name"]({b});
  nwr["public_transport"="platform"]["name"]({b});
);
out center;
"""


def _cache_path(query: str):
    import hashlib
    d = config.DATA_DIR / "osm_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(query.encode()).hexdigest()[:20] + ".json")


def _post(query: str, attempts_per_mirror: int = 2, deadline_s: float = 75.0) -> dict:
    """POST an Overpass query, trying several public mirrors with backoff. Results are cached on disk
    (OpenStreetMap features barely change during a hackathon), so repeat requests are instant."""
    import json
    import time as _t
    cp = _cache_path(query)
    if cp.exists() and _t.time() - cp.stat().st_mtime < CACHE_TTL_S:
        try:
            return json.loads(cp.read_text())
        except Exception:
            pass
    errors = []
    t_end = _t.time() + deadline_s
    for attempt in range(attempts_per_mirror):
        for url in ENDPOINTS:
            remaining = t_end - _t.time()
            if remaining < 3:
                raise RuntimeError("Overpass timed out: " + "; ".join(errors[-4:]))
            try:
                r = httpx.post(url, data={"data": query}, timeout=min(35.0, remaining),
                               headers={"User-Agent": "EchoX-CamHack/0.2 (hackathon prototype)"})
                if r.status_code in (429, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"busy ({r.status_code})", request=r.request, response=r)
                r.raise_for_status()
                js = r.json()
                if "remark" in js and not js.get("elements") and "runtime error" in str(js.get("remark", "")):
                    raise RuntimeError(js["remark"][:120])
                cp.write_text(json.dumps(js))
                return js
            except Exception as e:  # try the next mirror
                errors.append(f"{url.split('/')[2]}: {str(e)[:80]}")
                log.warning("Overpass %s failed: %s", url, e)
        _t.sleep(2.0 * (attempt + 1))
    raise RuntimeError("all Overpass mirrors failed: " + "; ".join(errors[-4:]))


def _center(el) -> tuple[float, float] | None:
    if "lat" in el and "lon" in el:
        return el["lat"], el["lon"]
    if "center" in el:
        return el["center"]["lat"], el["center"]["lon"]
    if "bounds" in el:
        b = el["bounds"]
        return (b["minlat"] + b["maxlat"]) / 2, (b["minlon"] + b["maxlon"]) / 2
    if el.get("geometry"):
        g = el["geometry"]
        return sum(p["lat"] for p in g) / len(g), sum(p["lon"] for p in g) / len(g)
    return None


def _line(el, frame) -> np.ndarray | None:
    g = el.get("geometry")
    if not g:
        return None
    lat = np.array([p["lat"] for p in g])
    lon = np.array([p["lon"] for p in g])
    x, y = frame.to_xy(lat, lon)
    return np.column_stack([x, y])


def classify_into(world: World, elements: list, frame) -> None:
    for el in elements:
        tags = el.get("tags", {})
        typ = el.get("type")
        c = _center(el)
        name = tags.get("name")
        if name and c:
            x, y = frame.to_xy(*c)
            world.names.append((name.lower(), float(x), float(y)))

        ww = tags.get("waterway")
        if ww in ("river", "stream", "canal", "drain") and typ == "way":
            ln = _line(el, frame)
            if ln is not None:
                world.add_line("water", ln)
        if ww == "weir":
            if typ == "way":
                ln = _line(el, frame)
                if ln is not None:
                    world.add_line("water", ln)
                    world.add_point("weir", *ln.mean(axis=0))
            elif c:
                world.add_point("weir", *frame.to_xy(*c))
        if tags.get("natural") == "water" and typ == "way":
            ln = _line(el, frame)
            if ln is not None:
                world.add_line("water", ln)
        if tags.get("amenity") == "fountain" and c:
            world.add_point("fountain", *frame.to_xy(*c))
        if c and (tags.get("crossing") == "traffic_signals" or tags.get("highway") == "traffic_signals"):
            world.add_point("signal_crossing", *frame.to_xy(*c))
        if tags.get("amenity") == "place_of_worship" and c:
            world.add_point("church", *frame.to_xy(*c))
        hw = tags.get("highway")
        if hw in ("motorway", "trunk", "primary", "secondary", "tertiary") and typ == "way":
            ln = _line(el, frame)
            if ln is not None:
                world.add_line("major_road", ln)
        if tags.get("railway") in ("rail", "light_rail", "tram") and typ == "way":
            ln = _line(el, frame)
            if ln is not None:
                world.add_line("railway", ln)
        if tags.get("railway") == "level_crossing" and c:
            world.add_point("level_crossing", *frame.to_xy(*c))
        if (tags.get("leisure") in ("park", "garden", "nature_reserve", "common") or
                tags.get("landuse") in ("grass", "forest", "recreation_ground", "meadow", "village_green")):
            ln = _line(el, frame)
            if ln is not None:
                world.add_line("green_edge", ln)
                world.add_point("green", *ln.mean(axis=0))
            elif c:
                world.add_point("green", *frame.to_xy(*c))
        if tags.get("power") in ("substation", "transformer") and c:
            world.add_point("substation", *frame.to_xy(*c))
        if c and (tags.get("amenity") in ("pub", "bar", "cafe", "restaurant", "marketplace", "fast_food")
                  or "shop" in tags):
            world.add_point("social", *frame.to_xy(*c))
        if "building" in tags and c:
            world.add_point("building", *frame.to_xy(*c))


def build_osm_world(grid, margin_m: float = 400.0) -> World:
    """Fetch and classify OSM features for the grid's bounding box (+margin)."""
    s, w, n, e = grid.bbox(margin_m)
    b = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    world = World(source="osm")
    main = _post(_query_main(b), deadline_s=75.0)
    classify_into(world, main.get("elements", []), grid.frame)
    try:
        dense = _post(_query_dense(b), deadline_s=40.0)
        classify_into(world, dense.get("elements", []), grid.frame)
    except Exception as ex:
        world.notes.append(f"buildings/shops not loaded: {ex}")
    # De-duplicate names
    seen, uniq = set(), []
    for nm in world.names:
        if nm[0] not in seen and len(nm[0]) >= 4:
            seen.add(nm[0])
            uniq.append(nm)
    world.names = uniq
    log.info("OSM world: %s", world.summary())
    return world


def can_use_network() -> bool:
    return not config.OFFLINE
