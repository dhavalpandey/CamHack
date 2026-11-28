"""Run an instant simulated game in the terminal and print the error of every reveal.

    python scripts/run_demo.py --rounds 8 --seed 1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.game import simulate_game  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--radius", type=float, default=1000)
a = ap.parse_args()
g = simulate_game(radius_m=a.radius, rounds=a.rounds, seed=a.seed)["game"]
print(f"{'reveal':>6} {'trigger':>7} {'error':>8} {'50% radius':>11}  strongest cues")
for r in g.rounds:
    cues = [f"{c['key']}({c['strength']:.2f})" for c in r.result["cues"] if c["spatial"] and c["strength"] > 0.05]
    print(f"{r.index:>6} {r.reason:>7} {r.error_m:>7.0f}m {r.result['radius50_m']:>10.0f}m  {', '.join(cues)}")
errs = sorted(r.error_m for r in g.rounds)
print(f"median error: {errs[len(errs) // 2]:.0f} m")
