#!/usr/bin/env python3
"""Rebuild the example scenario around given LW1 / LW2 positions (e.g. the AERPAW towers).

Writes scenario/trajectories/{LW1,LW2,drone}.waypoints (QGC WPL 110) and updates the origin and
duration in scenario/global.json. The drone mission keeps the same shape relative to the
LW1->LW2 baseline (length B): it starts on the ground at (B/3 along, 0.75 B across), climbs, flies
toward LW1 to (B/3, B/3), then parallel to the baseline to (0.75 B, B/3).

  python3 tools/make_scenario.py --lw1 LAT LON ALT_MSL --lw2 LAT LON ALT_MSL \
          [--ground-msl M] [--side left|right] [--alt-agl 40] [--speed 20] [--climb 8]

ALT_MSL is the antenna height above mean sea level; --ground-msl is the ground elevation at the
drone's home (default: lower of the two antenna altitudes minus 5 m). --side picks which side of
the LW1->LW2 line the drone flies on (left = counter-clockwise from the baseline direction).
"""
import argparse
import json
import math
import os

A, F = 6378137.0, 1 / 298.257223563
E2 = F * (2 - F)


def enu_of(p, o):  # small-area geodetic -> local ENU (east, north) in metres
    s = math.sin(math.radians(o[0]))
    rm, rn = A * (1 - E2) / (1 - E2 * s * s) ** 1.5, A / math.sqrt(1 - E2 * s * s)
    return (math.radians(p[1] - o[1]) * rn * math.cos(math.radians(o[0])), math.radians(p[0] - o[0]) * rm)


def latlon_of(e, n, o):
    s = math.sin(math.radians(o[0]))
    rm, rn = A * (1 - E2) / (1 - E2 * s * s) ** 1.5, A / math.sqrt(1 - E2 * s * s)
    return o[0] + math.degrees(n / rm), o[1] + math.degrees(e / (rn * math.cos(math.radians(o[0]))))


def wpl(items):  # (frame, cmd, p1, p2, lat, lon, alt)
    out = ["QGC WPL 110"]
    for i, (fr, cmd, p1, p2, la, lo, al) in enumerate(items):
        out.append("\t".join(str(x) for x in [i, int(i == 0), fr, cmd, p1, p2, 0, 0, f"{la:.8f}", f"{lo:.8f}", al, 1]))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lw1", nargs=3, type=float, required=True, metavar=("LAT", "LON", "ALT_MSL"))
    ap.add_argument("--lw2", nargs=3, type=float, required=True, metavar=("LAT", "LON", "ALT_MSL"))
    ap.add_argument("--ground-msl", type=float)
    ap.add_argument("--side", choices=["left", "right"], default="left")
    ap.add_argument("--alt-agl", type=float, default=40.0)
    ap.add_argument("--speed", type=float, default=20.0)
    ap.add_argument("--climb", type=float, default=8.0)
    ap.add_argument("--scenario", default=os.path.join(os.path.dirname(__file__), "..", "scenario"))
    a = ap.parse_args()

    lw1, lw2 = tuple(a.lw1), tuple(a.lw2)
    ground = a.ground_msl if a.ground_msl is not None else min(lw1[2], lw2[2]) - 5.0
    e2, n2 = enu_of(lw2, lw1)
    B = math.hypot(e2, n2)
    u = (e2 / B, n2 / B)                                        # along the baseline
    v = (-u[1], u[0]) if a.side == "left" else (u[1], -u[0])    # across the baseline

    def pt(along, across):
        return latlon_of(along * u[0] + across * v[0], along * u[1] + across * v[1], lw1)

    home, wp1, wp2 = pt(B / 3, 0.75 * B), pt(B / 3, B / 3), pt(0.75 * B, B / 3)
    d = os.path.join(a.scenario, "trajectories")
    open(os.path.join(d, "LW1.waypoints"), "w").write(wpl([(0, 16, 0, 0, lw1[0], lw1[1], lw1[2])]))
    open(os.path.join(d, "LW2.waypoints"), "w").write(wpl([(0, 16, 0, 0, lw2[0], lw2[1], lw2[2])]))
    open(os.path.join(d, "drone.waypoints"), "w").write(wpl([
        (0, 16, 0, 0, home[0], home[1], ground),
        (3, 178, 0, a.speed, 0, 0, 0),
        (3, 22, 0, 0, 0, 0, a.alt_agl),
        (3, 16, 0, 0, wp1[0], wp1[1], a.alt_agl),
        (3, 16, 0, 0, wp2[0], wp2[1], a.alt_agl),
    ]))
    t_end = a.alt_agl / a.climb + 2 * (0.75 * B - B / 3) / a.speed  # climb + two equal legs
    gpath = os.path.join(a.scenario, "global.json")
    g = json.load(open(gpath))
    g["origin"] = {"lat_deg": lw1[0], "lon_deg": lw1[1], "alt_m": ground}
    g["simulation"]["duration_s"] = math.ceil(t_end)
    json.dump(g, open(gpath, "w"), indent=2)
    nfile = os.path.join(a.scenario, "nodes", "drone.json")
    n = json.load(open(nfile))
    n["climb_rate_mps"] = a.climb
    json.dump(n, open(nfile, "w"), indent=2)
    print(f"LW1->LW2 baseline {B:.1f} m, bearing {math.degrees(math.atan2(u[0], u[1])) % 360:.1f} deg; "
          f"drone home {home[0]:.6f}, {home[1]:.6f}; mission {t_end:.1f} s; wrote {d} and {gpath}")


if __name__ == "__main__":
    main()
