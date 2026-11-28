"""Live bus locations (England) from the Bus Open Data Service SIRI-VM feed.

Register for a free API key at https://data.bus-data.dft.gov.uk/ and set BODS_API_KEY.
Without a key the bus cue is simply skipped.
"""
from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from datetime import datetime

import httpx

from .. import config
from .tracks import Sample, TrackStore

log = logging.getLogger("echox.bods")

API = "https://data.bus-data.dft.gov.uk/api/v1/datafeed/"
NS = {"s": "http://www.siri.org.uk/siri"}


def _ts(text: str | None) -> float | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def fetch_siri(bbox) -> str:
    s, w, n, e = bbox
    r = httpx.get(API, params={"boundingBox": f"{w},{s},{e},{n}", "api_key": config.BODS_API_KEY},
                  timeout=config.HTTP_TIMEOUT_S)
    r.raise_for_status()
    return r.text


def ingest_siri(xml_text: str, store: TrackStore, frame) -> int:
    root = ET.fromstring(xml_text)
    n = 0
    for va in root.iter("{http://www.siri.org.uk/siri}VehicleActivity"):
        mvj = va.find("s:MonitoredVehicleJourney", NS)
        if mvj is None:
            continue
        loc = mvj.find("s:VehicleLocation", NS)
        if loc is None:
            continue
        try:
            lon = float(loc.findtext("s:Longitude", namespaces=NS))
            lat = float(loc.findtext("s:Latitude", namespaces=NS))
        except (TypeError, ValueError):
            continue
        t = _ts(va.findtext("s:RecordedAtTime", namespaces=NS))
        if t is None:
            continue
        vid = mvj.findtext("s:VehicleRef", namespaces=NS) or f"bus{n}"
        line = mvj.findtext("s:PublishedLineName", namespaces=NS) or mvj.findtext("s:LineRef", namespaces=NS) or ""
        x, y = frame.to_xy(lat, lon)
        store.add_sample(vid, Sample(t=t, x=float(x), y=float(y), z=0.0), label=f"Bus {line}".strip())
        n += 1
    return n
