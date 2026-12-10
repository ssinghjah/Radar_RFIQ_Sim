#!/usr/bin/env python3
"""Map of the nodes, the UAV trajectory and the UAV position at one instant.
  python3 tools/plot_position.py --config scenario/global.json --t 10
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P            # noqa: E402
from make_scenario import latlon_of  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--t", type=float, default=10.0)
a_ = ap.parse_args()
s = P.Scenario(a_.config); o = (s.g["origin"]["lat_deg"], s.g["origin"]["lon_deg"])
d = s.traj; u = d[d.node == s.tgt]; lw1 = d[d.node == s.tx].iloc[0]; lw2 = d[d.node == s.bi].iloc[0]
r = u.iloc[(u.time_s - a_.t).abs().argmin()]
ll = lambda p: latlon_of(p.x_east_m, p.y_north_m, o)
dist = lambda p, q: float(np.sqrt((p.x_east_m - q.x_east_m) ** 2 + (p.y_north_m - q.y_north_m) ** 2 + (p.z_up_m - q.z_up_m) ** 2))
fig, a = plt.subplots(figsize=(10, 6.5))
sc = a.scatter(u.x_east_m[::100], u.y_north_m[::100], c=u.time_s[::100], s=6, cmap="viridis", zorder=2)
fig.colorbar(sc, ax=a, label="time [s]", shrink=0.45, pad=0.02)
for k, (t0, t1, lab) in enumerate(s.legs):           # direction arrow + label for each horizontal leg
    if not lab.startswith("fly"):
        continue
    p, q = u.iloc[(u.time_s - (0.35 * t1 + 0.65 * t0)).abs().argmin()], u.iloc[(u.time_s - (0.65 * t1 + 0.35 * t0)).abs().argmin()]
    off = 14 if k % 2 else -18
    a.annotate("", (q.x_east_m, q.y_north_m + off), (p.x_east_m, p.y_north_m + off), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.2))
    a.text((p.x_east_m + q.x_east_m) / 2, (p.y_north_m + q.y_north_m) / 2 + 2.2 * off, f"{lab} {t0:.1f}–{t1:.1f} s", fontsize=8, ha="center", color="0.3")
s0 = u.iloc[0]
a.plot(s0.x_east_m, s0.y_north_m, "o", mfc="none", mec="k", ms=12, mew=1.5,
       label="take-off %.6f, %.6f (climb to %.0f m)" % (*ll(s0), u.z_up_m.max()), zorder=3)
a.plot(lw1.x_east_m, lw1.y_north_m, "^", ms=13, color="C0", label="%s (Tx + Rx): %.6f, %.6f" % (s.tx, *ll(lw1)), zorder=3)
a.plot(lw2.x_east_m, lw2.y_north_m, "s", ms=12, color="C1", label="%s (Rx): %.6f, %.6f" % (s.bi, *ll(lw2)), zorder=3)
a.plot(r.x_east_m, r.y_north_m, "*", ms=20, color="C3", mec="k", label="UAV at t = %g s: %.6f, %.6f, %.0f m AGL" % (r.time_s, *ll(r), r.z_up_m), zorder=4)
for nm, p in [(s.tx, lw1), (s.bi, lw2)]:
    a.annotate(nm, (p.x_east_m, p.y_north_m), textcoords="offset points", xytext=(8, -16))
a.text(r.x_east_m, r.y_north_m - 30, f"{dist(lw1, r):.0f} m to {s.tx}, {dist(lw2, r):.0f} m to {s.bi}", fontsize=8, ha="center", color="C3")
a.set_aspect("equal"); a.grid(alpha=.3); a.margins(0.08, 0.6)
a.set_xlabel(f"East of {s.tx} [m]"); a.set_ylabel(f"North of {s.tx} [m]")
a.set_title(f"UAV trajectory (0–{u.time_s.iloc[-1]:.0f} s) and position at t = {r.time_s:g} s; "
            f"{s.tx}–{s.bi} {dist(lw1, lw2):.0f} m", fontsize=11)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
out = os.path.join(s.figdir, f"uav_position_t{r.time_s:g}.png"); fig.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out)
