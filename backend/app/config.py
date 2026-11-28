"""Settings, read from environment variables (optionally a backend/.env file)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("ECHOX_DATA_DIR", BASE_DIR / "data"))


def _load_dotenv() -> None:
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# Optional credentials. Everything works without them (OpenSky runs anonymously, buses are skipped).
OPENSKY_CLIENT_ID = os.environ.get("OPENSKY_CLIENT_ID", "")
OPENSKY_CLIENT_SECRET = os.environ.get("OPENSKY_CLIENT_SECRET", "")
BODS_API_KEY = os.environ.get("BODS_API_KEY", "")

# Set ECHOX_OFFLINE=1 to never call external APIs (useful without internet).
OFFLINE = os.environ.get("ECHOX_OFFLINE", "0") == "1"

HTTP_TIMEOUT_S = 20.0
WALK_SPEED_MS = 1.5          # assumed max sustained walking speed of the hider
CATCH_RADIUS_M = 40.0        # catchers win inside this distance
ANALYSIS_SR = 16000          # all audio is resampled to this rate
SPEED_OF_SOUND_20C = 343.0


def speed_of_sound(temp_c: float | None) -> float:
    if temp_c is None:
        return SPEED_OF_SOUND_20C
    return 331.3 + 0.606 * float(temp_c)
