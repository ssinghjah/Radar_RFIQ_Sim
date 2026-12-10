#!/usr/bin/env python3
"""Maps of null_steering.py: post-processing SNR of the monostatic (LW1) and bistatic (LW2) echo for a UAV
at height h, omni vs the null-steered Yagi orientations, plus the antenna azimuth cut with its nulls."""
import argparse, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from null_steering import Pattern  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--grid", default="out/plots/null_steering_grid.npz")
ap.add_argument("--pattern", default="scenario/antennas/yagi6.csv"); ap.add_argument("--track", default=None)
ap.add_argument("--rows", default="0,1"); ap.add_argument("--out", default="out/plots/null_steering_maps.png")
a = ap.parse_args()
z = np.load(a.grid); xs, ys, p1, p2 = z["xs"], z["ys"], z["p1"], z["p2"]
pat = Pattern(a.pattern); thr = float(z["snr"]); dres = float(z["dres"])
track = np.loadtxt(a.track, delimiter=",", skiprows=1) if a.track else None
rows = [int(r) for r in a.rows.split(",")]
fig = plt.figure(figsize=(15, 5.2 * len(rows) + 0.3))
gs = fig.add_gridspec(len(rows), 3, width_ratios=[0.62, 1, 1], wspace=0.28, hspace=0.32)

def draw_ants(ax, b1, b2):
    for p, b, c, other in ((p1, b1, "C0", p2), (p2, b2, "C1", p1)):
        ax.plot(*p[:2], "^" if c == "C0" else "s", ms=11, color=c, mec="k", zorder=6)
        if np.isnan(b):
            continue
        for off, ls, lw in ((0, "-", 1.8), (-30, ":", 1.0), (30, ":", 1.0)):  # boresight and -3 dB edges
            t = np.radians(b + off); L = 700 if off == 0 else 900
            ax.plot([p[0], p[0] + L * np.sin(t)], [p[1], p[1] + L * np.cos(t)], ls, color=c, lw=lw, zorder=5)
        ax.plot([p[0], other[0]], [p[1], other[1]], color="k", lw=0.8, ls="--", zorder=5)  # null toward the other tower

for i, r in enumerate(rows):
    b1, b2 = z["bores"][r]; lab = str(z["labels"][r]); dpi = float(z["dpis"][r])
    ax = fig.add_subplot(gs[i, 0], projection="polar")
    cut = np.arange(-180, 180.1, 0.5); gdb = pat(cut, 0 * cut)
    if np.isnan(b1):
        ax.plot(np.radians(cut), np.zeros_like(cut), "k")
        ax.set_title("omni, 0 dBi (both towers)", fontsize=10)
    else:
        for b, c, name in ((b1, "C0", "LW1"), (b2, "C1", "LW2")):
            ax.plot(np.radians(cut + b), gdb, color=c, label=f"{name} boresight {b:.1f}°")
        ax.set_title(f"Yagi-6 azimuth cuts (compass)\n{lab}", fontsize=9)
        ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1); ax.set_rlim(-30, 12); ax.set_rticks([-20, -10, 0, 10])
    ax.tick_params(labelsize=7)
    for j, (key, name) in enumerate((("snr_m", "monostatic echo at LW1"), ("snr_b", "bistatic echo at LW2"))):
        ax = fig.add_subplot(gs[i, j + 1]); S = z[f"{key}_{r}"]
        im = ax.pcolormesh(xs, ys, S, vmin=-10, vmax=50, cmap="viridis", shading="auto", rasterized=True)
        ax.contour(xs, ys, S, [thr], colors="w", linewidths=1.6)
        if key == "snr_b":
            ax.contour(xs, ys, z["excess"], [dres], colors="r", linewidths=1.0, linestyles="--")
            ax.text(0.02, 0.02, f"direct path at LW2: {dpi:.1f} dBm ({dpi + 103.0:+.1f} dB re noise)\nred: R1+R2−L = c/B "
                    f"({dres:.0f} m): echo merged\nwith the direct path inside", transform=ax.transAxes, fontsize=7.5,
                    color="w", va="bottom")
        draw_ants(ax, b1, b2)
        if track is not None:
            ax.plot(track[:, 0], track[:, 1], color="m", lw=1.6, zorder=7)
        ax.set_aspect("equal"); ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1])
        ax.set_xlabel("East of take-off point [m]"); ax.set_ylabel("North [m]")
        ax.set_title(f"{name}: SNR after processing (white: {thr:g} dB)", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85, label="dB")
fig.savefig(a.out, dpi=120, bbox_inches="tight"); print("wrote", a.out)
