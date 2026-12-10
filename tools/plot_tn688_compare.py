#!/usr/bin/env python3
"""Polar overlays: NBS TN 688 Yagi (NEC-2) vs the echo_twin model with the same element count and boom length.

  python3 tools/plot_tn688_compare.py --in out/results/tn688_compare --booms 0.8 1.2 2.2
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", default="out/results/tn688_compare")
ap.add_argument("--booms", type=float, nargs="+", default=[0.8, 1.2, 2.2]); a = ap.parse_args()
res = json.load(open(a.inp + ".json"))
INK, BLUE, MUTED, FLOOR, TOP = "#2C2C2A", "#257de0", "#666666", -30.0, 20.0
plt.rcParams.update({"font.size": 15, "xtick.color": MUTED, "ytick.color": MUTED})
TICKS = np.arange(0, 360, 10)
lab = lambda t: f"{int(t if t <= 180 else t - 360)}°".replace("-", "−")
fig, ax = plt.subplots(2, len(a.booms), figsize=(8.0 * len(a.booms), 18.5), subplot_kw={"projection": "polar"},
                       gridspec_kw={"wspace": 0.30, "hspace": 0.40})
ax = ax.reshape(2, len(a.booms))
for j, b in enumerate(a.booms):
    r = res[f"{b:g}"]; d = np.load(f"{a.inp}_{b:g}.npz"); th = np.radians(d["ang"])
    for c, (plane, key) in enumerate((("Azimuth plane", "az"), ("Elevation plane", "el"))):
        A = ax[c, j]
        A.plot(th, np.clip(d[f"model_{key}"], FLOOR, None), color=BLUE, lw=2.4, label="Our model")
        A.plot(th, np.clip(d[f"nec_{key}"], FLOOR, None), color=INK, lw=2.4, label="TN 688 design (NEC)")
        A.set_theta_zero_location("E"); A.set_rlim(FLOOR, TOP); A.set_rticks([-20, -10, 0, 10])
        A.set_yticklabels(["−20", "−10", "0 dBi", "10"], fontsize=15); A.set_rlabel_position(100)
        for t in A.get_yticklabels():
            t.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        A.grid(color="#d6d6d6", lw=0.7)
        A.set_xticks(np.radians(TICKS)); A.set_xticklabels([lab(t) for t in TICKS], fontsize=15); A.tick_params(axis="x", pad=8)
        n, m = r["nec"], r["model"]
        A.text(0.5, -0.11, f"TN 688: {n['peak_dbi']:.1f} dBi, beam {n['hpbw_' + key]:.0f}°\nmodel: {m['peak_dbi']:.1f} dBi, beam {m['hpbw_' + key]:.0f}°",
               transform=A.transAxes, ha="center", va="top", fontsize=19, color=INK, linespacing=1.35)
        if c == 0:
            A.set_title(f"{b:g} λ boom, {r['elements']} elements", fontsize=26, pad=46)
        if j == 0:
            A.text(-0.25, 0.5, plane, transform=A.transAxes, rotation=90, va="center", ha="center", fontsize=26)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=22, frameon=False, bbox_to_anchor=(0.5, 1.0))
out = a.inp + "_patterns.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); print("wrote", out)
