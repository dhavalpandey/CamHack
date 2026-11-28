"""Detectors and cues, checked on physically simulated audio from the demo town."""
import numpy as np
import pytest

from app.audio import detectors
from app.cues import Context, cue_aircraft
from app.feeds.tracks import TrackStore
from app.geo import Grid, LocalFrame
from app.sim.synth import SimHider, SyntheticTraffic, synthesize_clip, synthetic_world

R = 1000.0
T0 = 1_800_000_000.0
SR = 16000


class Fixed:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def pos(self, t):
        t = np.asarray(t, float)
        return np.full_like(t, self.x), np.full_like(t, self.y)


@pytest.fixture(scope="module")
def world():
    return synthetic_world(R)


@pytest.fixture()
def quiet_traffic():
    tr = SyntheticTraffic(R, T0)
    tr.flights, tr.bus_routes = [], []
    return tr


def test_crossing_beeps_detected_near_crossing(world, quiet_traffic):
    x, y = world.points["signal_crossing"][0] + [10, 5]
    a = synthesize_clip(world, quiet_traffic, Fixed(x, y), T0, 30, 340, seed=1)
    d = detectors.detect_crossing_beeps(a, SR)
    assert d["confidence"] > 0.6


def test_no_crossing_beeps_far_away(world, quiet_traffic):
    a = synthesize_clip(world, quiet_traffic, Fixed(0.5 * R, 0.6 * R), T0, 30, 340, seed=1)
    assert detectors.detect_crossing_beeps(a, SR)["confidence"] < 0.2


def test_water_detected_by_river(world, quiet_traffic):
    a = synthesize_clip(world, quiet_traffic, Fixed(0, 0.25 * R + 15), T0, 30, 340, seed=1)
    assert detectors.detect_water(a, SR)["confidence"] > 0.5


def test_transformer_hum_near_substation(world, quiet_traffic):
    x, y = world.points["substation"][0] + [20, 0]
    a = synthesize_clip(world, quiet_traffic, Fixed(x, y), T0, 30, 340, seed=1)
    h = detectors.detect_hum(a, SR)
    assert h["confidence"] > 0.5 and h["enf_mean_hz"] is not None
    assert abs(h["enf_mean_hz"] - 50.0) < 0.1


def test_no_false_plane_in_quiet_street(world, quiet_traffic):
    a = synthesize_clip(world, quiet_traffic, Fixed(0.5 * R, 0.6 * R), T0, 30, 340, seed=2)
    assert detectors.detect_aircraft(a, SR)["confidence"] < 0.3


def test_plane_pass_localises_listener(world):
    """A simulated low pass: the true position must be in the high-likelihood region."""
    frame = LocalFrame(52.2053, 0.1218)
    grid = Grid(frame, R, 30)
    traffic = SyntheticTraffic(R, T0)
    hider = SimHider(R, T0)
    ac, bs = TrackStore("aircraft"), TrackStore("bus")
    hits = 0
    for f in traffic.flights[2:7]:
        t0 = f["t_cpa"] - 30
        traffic.publish(t0 + 80, ac, bs)
        a = synthesize_clip(world, traffic, hider, t0, 60, 340)
        det = detectors.detect_aircraft(a, SR)
        cue = cue_aircraft(det, Context(grid, world, ac, bs, t0, 60, 340.0))
        if cue.likelihood is None:
            continue
        hx, hy = hider.pos(t0 + 30)
        i, j = grid.nearest_index(float(hx), float(hy))
        if cue.likelihood[i, j] > 0.5:
            hits += 1
    assert hits >= 4
