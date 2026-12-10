#!/usr/bin/env python3
"""Azimuth-plane and elevation-plane polar plots of an echo_twin gain table, in the style of plot_yagi_elements.py.

  python3 tools/plot_pattern_polar.py --pattern scenario/antennas/tn688_5el_fine.csv \
      --title "5-element Yagi, NBS TN 688 (measured)" --out out/results/tn688_5el_polar.png
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from null_steering import Pattern  # noqa: E402  (bilinear lookup, as the engine)

ap = argparse.ArgumentParser(); ap.add_argument("--pattern", required=True); ap.add_argument("--title", default="")
ap.add_argument("--out", required=True); ap.add_argument("--min-depth", type=float, default=15.0,
                                                          help="mark minima at least this many dB below the peak")
a = ap.parse_args()
P = Pattern(a.pattern)
BLUE, INK, MUTED, FLOOR, TOP = "#257de0", "#191919", "#666666", -30.0, 15.0
plt.rcParams.update({"font.size": 13, "xtick.color": MUTED, "ytick.color": MUTED})
deg = np.round(np.arange(-180, 180.001, 0.25), 4); th = np.radians(deg)
g_az = P(deg, 0 * deg)
e = np.where(np.abs(deg) <= 90, deg, np.sign(deg) * (180 - np.abs(deg)))
g_el = P(np.where(np.abs(deg) > 90, 180.0, 0.0), e)
pk = float(P(0.0, 0.0))
h = deg >= 0
hp = lambda g: 2 * float(deg[h][np.argmax(g[h] < pk - 3)])
def minima(g):                       # local minima well below the peak and at least 2 dB below the nearby lobes
    x, y = deg[h], g[h]
    k = np.where((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:]) & (y[1:-1] < pk - a.min_depth))[0] + 1
    w = int(15 / 0.25)
    k = [i for i in k if min(y[max(0, i - w):i].max(), y[i + 1:i + w + 1].max() if i + 1 < len(y) else 99) - y[i] >= 2.0]
    out = []
    for i in k:                                       # one entry per dip (a flat bottom can give two minima)
        if out and x[i] - out[-1][0] < 2.0:
            if y[i] < out[-1][1]:
                out[-1] = (float(x[i]), float(y[i]))
            continue
        out.append((float(x[i]), float(y[i])))
    return out
TICKS = np.arange(0, 360, 10)
lab = lambda t: f"{int(t if t <= 180 else t - 360)}°".replace("-", "−")
fig, ax = plt.subplots(1, 2, figsize=(17, 9.5), subplot_kw={"projection": "polar"}, gridspec_kw={"wspace": 0.32})
for A, (g, plane) in zip(ax, ((g_az, "Azimuth plane"), (g_el, "Elevation plane"))):
    rr = np.clip(g, FLOOR, None)
    A.fill(th, rr, color=BLUE, alpha=0.15, lw=0); A.plot(th, rr, color=BLUE, lw=2.2)
    A.set_theta_zero_location("E"); A.set_rlim(FLOOR, TOP); A.set_rticks([-20, -10, 0, 10])
    A.set_yticklabels(["−20", "−10", "0 dBi", "10"], fontsize=15); A.set_rlabel_position(100)
    for t in A.get_yticklabels():
        t.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    A.grid(color="#d6d6d6", lw=0.7)
    A.set_xticks(np.radians(TICKS)); A.set_xticklabels([lab(t) for t in TICKS], fontsize=15); A.tick_params(axis="x", pad=8)
    A.set_title(plane, fontsize=26, pad=46)
    mins = minima(g)
    for m, _ in mins:
        for sg in (1, -1):
            A.plot([np.radians(sg * m)] * 2, [FLOOR, TOP], color=INK, lw=1.3, ls="--")
    items = [f"±{m:.1f}° ({v:.1f} dBi)".replace("-", "−") for m, v in mins]
    txt = "minima at " + ",\n".join(", ".join(items[i:i + 2]) for i in range(0, len(items), 2))
    A.text(0.5, -0.12, txt, transform=A.transAxes, ha="center", va="top", fontsize=18, color=INK, linespacing=1.35)
fig.suptitle(a.title + f"\n{pk:.1f} dBi peak, beam {hp(g_az):.0f}° × {hp(g_el):.0f}°, front-to-back "
             f"{pk - float(P(180.0, 0.0)):.1f} dB", fontsize=21, y=1.06)
fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out)
