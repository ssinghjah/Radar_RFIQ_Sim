#!/usr/bin/env python3
"""Front view of the two towers with their Yagis tilted up so the pattern's lowest point in front of the antenna
lies along the line of sight to the other tower. True angles (equal axis scales); pattern radius = gain above a floor.

  python3 tools/plot_null_tilt.py --pattern scenario/antennas/tn688_5el_fine.csv --tilt 60.5 \
      --name "5-element Yagi (NBS TN 688)" --out out/results/null_tilt_5el.png
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc
sys.path.insert(0, os.path.dirname(__file__))
from null_steering import Pattern  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--pattern", required=True); ap.add_argument("--tilt", type=float, required=True)
ap.add_argument("--name", default="Yagi"); ap.add_argument("--out", required=True)
ap.add_argument("--baseline", type=float, default=460.5); ap.add_argument("--h-tower", type=float, default=20.0)
ap.add_argument("--h-uav", type=float, default=50.0); ap.add_argument("--elements", type=int, default=5)
a = ap.parse_args()
P = Pattern(a.pattern); FLOOR = -20.0                                   # pattern radius: gain above -20 dBi
psi = np.arange(-180, 180.01, 0.25)                                    # angle from boresight, + towards antenna "up"
g = np.where(np.abs(psi) <= 90, P(0 * psi, psi), P(180.0 + 0 * psi, np.sign(psi) * (180 - np.abs(psi))))
pk = float(P(0.0, 0.0)); g_null = float(P(0.0, -a.tilt))
BLUE, ORANGE, INK, MUTED, PURP = "#257de0", "#f47230", "#2C2C2A", "#888780", "#3C3489"
plt.rcParams.update({"font.size": 15})
SCALE = 3.0
fig, axs = plt.subplots(1, 2, figsize=(18, 7.2), gridspec_kw={"wspace": 0.06})
L, H = a.baseline, a.h_tower
towers = [("LW2", +1, ORANGE, "receives only", "LW1"), ("LW1", -1, BLUE, "transmits + receives", "LW2")]
for ax, (name, s, c, role, other) in zip(axs, towers):
    ab = a.tilt if s > 0 else 180 - a.tilt                              # boresight angle in the figure (deg from +x)
    alpha = np.radians(ab + s * psi)                                    # + psi rotates towards the antenna's up side
    r = (np.clip(g, FLOOR, None) - FLOOR) * SCALE
    ax.fill(r * np.cos(alpha), H + r * np.sin(alpha), color=c, alpha=0.13, lw=0)
    ax.plot(r * np.cos(alpha), H + r * np.sin(alpha), color=c, lw=2.2)
    ax.axhline(0, color=MUTED, lw=1.4, zorder=1)
    ax.plot([0, 0], [0, H], color="#5F5E5A", lw=5, solid_capstyle="butt", zorder=4)               # mast
    bx, by = np.cos(np.radians(ab)), np.sin(np.radians(ab))
    ax.plot(bx * np.array([-5, 15]), H + by * np.array([-5, 15]), color=INK, lw=3.5, zorder=7)     # Yagi boom
    pos = np.linspace(-4, 14, a.elements)
    ax.scatter(bx * pos, H + by * pos, s=[90] + [55] * (a.elements - 1), color=INK, zorder=8)       # elements (end-on)
    rb = (pk - FLOOR) * SCALE
    ax.annotate("", (bx * (rb + 16), H + by * (rb + 16)), (bx * 18, H + by * 18),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4, mutation_scale=22), zorder=6)
    ax.text(bx * (rb + 22), H + by * (rb + 22), "boresight", color=c, ha="center", va="bottom", fontsize=16)
    arc_r = 34                                                                                     # tilt angle arc
    th1, th2 = (0, ab) if s > 0 else (ab, 180)
    ax.add_patch(Arc((0, H), 2 * arc_r, 2 * arc_r, theta1=th1, theta2=th2, color=INK, lw=1.6, zorder=6))
    am = np.radians(16 if s > 0 else 164)
    ax.text(54 * np.cos(am), H + 54 * np.sin(am), f"{a.tilt:g}°", color=INK, ha="center",
            va="center", fontsize=17, fontweight="bold")
    rn = (g_null - FLOOR) * SCALE                                                                  # line of sight + dip
    ax.annotate("", (s * 150, H), (0, H), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, ls="--",
                mutation_scale=18), zorder=5)
    ax.plot(s * rn, H, "o", ms=10, color=c, mec="white", mew=1.5, zorder=9)
    ax.text(s * 150, H - 6, f"to {other}, {L:.0f} m away\ngain this way {g_null:.1f} dBi\n({pk - g_null:.1f} dB below peak)",
            ha="right" if s > 0 else "left", va="top", fontsize=14.5, color=INK, linespacing=1.35)
    ax.plot([-155, 155], [a.h_uav, a.h_uav], color=PURP, lw=2, zorder=2)
    ax.text(-s * 150, a.h_uav + 3, f"UAV route, {a.h_uav:.0f} m", color=PURP, ha="left" if s > 0 else "right",
            va="bottom", fontsize=14.5)
    ax.set_title(f"{name}: {role}", fontsize=18, color=c, fontweight="bold", pad=4)
    ax.set_aspect("equal"); ax.set_xlim(-155, 155); ax.set_ylim(-45, 132)
    ax.set_xticks([]); ax.set_yticks([0, 20, 50, 100]); ax.set_ylabel("Height (m)" if s > 0 else "")
    if s < 0:
        ax.set_yticklabels([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
fig.canvas.draw()
top = max(ax.get_position().y1 for ax in axs)
fig.suptitle(f"{a.name}, both antennas tilted up {a.tilt:g}°", fontsize=19, y=top + 0.13)
fig.savefig(a.out, dpi=170, bbox_inches="tight"); print("wrote", a.out, "peak", pk, "dip", g_null)
