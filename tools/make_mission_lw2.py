#!/usr/bin/env python3
"""Drone mission: take off at a given point, climb, fly to a turn point short of LW2, and fly back.
  python3 tools/make_mission_lw2.py --home 35.727490 -78.696133 --alt 50 --speed 10 --stop 30"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from make_scenario import enu_of, latlon_of, wpl  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--home", nargs=2, type=float, required=True); ap.add_argument("--alt", type=float, default=50)
ap.add_argument("--speed", type=float, default=10); ap.add_argument("--climb", type=float, default=8)
ap.add_argument("--stop", type=float, default=30, help="turn this many metres (horizontal) short of LW2")
ap.add_argument("--scenario", default=os.path.join(os.path.dirname(__file__), "..", "scenario")); a = ap.parse_args()
sc = a.scenario
lw1 = [float(x) for x in open(f"{sc}/trajectories/LW1.waypoints").read().split("\n")[1].split()[8:10]]
lw2 = [float(x) for x in open(f"{sc}/trajectories/LW2.waypoints").read().split("\n")[1].split()[8:10]]
ground = json.load(open(f"{sc}/global.json"))["origin"]["alt_m"]
he, hn = enu_of(tuple(a.home), tuple(lw1)); e2, n2 = enu_of(tuple(lw2), tuple(lw1))
L = math.hypot(e2 - he, n2 - hn); ux, uy = (e2 - he) / L, (n2 - hn) / L
wp = latlon_of(he + (L - a.stop) * ux, hn + (L - a.stop) * uy, tuple(lw1))
open(f"{sc}/trajectories/drone.waypoints", "w").write(wpl([
    (0, 16, 0, 0, a.home[0], a.home[1], ground), (3, 178, 0, a.speed, 0, 0, 0), (3, 22, 0, 0, 0, 0, a.alt),
    (3, 16, 0, 0, wp[0], wp[1], a.alt), (3, 16, 0, 0, a.home[0], a.home[1], a.alt)]))
t_end = a.alt / a.climb + 2 * (L - a.stop) / a.speed
g = json.load(open(f"{sc}/global.json")); g["simulation"]["duration_s"] = math.ceil(t_end) + 1
json.dump(g, open(f"{sc}/global.json", "w"), indent=2)
n = json.load(open(f"{sc}/nodes/drone.json")); n["climb_rate_mps"] = a.climb; json.dump(n, open(f"{sc}/nodes/drone.json", "w"), indent=2)
print(f"turn point {wp[0]:.6f}, {wp[1]:.6f} ({L - a.stop:.0f} m out); mission {t_end:.1f} s; run {g['simulation']['duration_s']} s")
