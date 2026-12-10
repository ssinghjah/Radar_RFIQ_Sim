#!/usr/bin/env python3
"""Azimuth-plane and elevation-plane gain of the echo_twin Yagi model for several element counts.
  python3 tools/plot_yagi_elements.py --n 4 6 8 10 --out out/results/yagi_elements_patterns.png"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from make_yagi_pattern import yagi_gain_dbi  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, nargs="+", default=[4, 6, 8, 10])
ap.add_argument("--spacing", type=float, default=0.26); ap.add_argument("--hw", type=float, default=0.25)
ap.add_argument("--out", default="out/results/yagi_elements_patterns.png"); a = ap.parse_args()
BLUE, INK, MUTED, FLOOR = "#257de0", "#191919", "#666666", -30.0
plt.rcParams.update({"font.size": 13, "xtick.color": MUTED, "ytick.color": MUTED})
fa, fe = np.meshgrid(np.linspace(-180, 180, 1441)[:-1], np.linspace(-90, 90, 721))
th = np.radians(np.linspace(-180, 180, 7201)); deg = np.degrees(th)

fig, ax = plt.subplots(2, len(a.n), figsize=(8.0 * len(a.n), 18), subplot_kw={"projection": "polar"},
                       gridspec_kw={"wspace": 0.30, "hspace": 0.42})
ax = ax.reshape(2, len(a.n))                                                 # rows: azimuth / elevation plane; columns: element count
TICKS = np.arange(0, 360, 10)
tick_label = lambda t: f"{int(t if t <= 180 else t - 360)}°".replace("-", "−")
rows = []
fmt = lambda v: ", ".join(f"±{x:.1f}°" for x in v)
_per = lambda v: len(v) if len(v) <= 3 else -(-len(v) // 2)                 # at most two balanced lines
wrap = lambda v: ",\n".join(", ".join(f"±{x:.1f}°" for x in v[i:i + _per(v)]) for i in range(0, len(v), _per(v)))
for j, n in enumerate(a.n):
    U = yagi_gain_dbi(fa, fe, n, a.spacing, a.hw); pt = np.sum(U * np.cos(np.radians(fe))) * np.radians(0.25) ** 2
    G = lambda az, el: 10 * np.log10(4 * np.pi * yagi_gain_dbi(az, el, n, a.spacing, a.hw) / pt + 1e-30)
    pk = float(G(0.0, 0.0))
    g_az = G(deg, 0 * deg)                                                  # azimuth plane, seen from above
    el = np.clip(deg, -90, 90); azb = np.where(np.abs(deg) > 90, 180.0, 0.0)  # elevation plane: front half az 0, back half az 180
    g_el = G(azb, np.where(np.abs(deg) > 90, np.sign(deg) * (180 - np.abs(deg)), el))
    half = deg[(deg >= 0)]
    hpa = 2 * half[np.argmax(G(half, 0 * half) < pk - 3)]; hpe = 2 * half[np.argmax(G(0 * half, np.clip(half, 0, 90)) < pk - 3)]
    hf = np.linspace(0, 180, 36001)                                          # 0.005° grid, angle from boresight
    def find_nulls(g):                                                       # local minima more than 25 dB below the peak
        k = np.where((g[1:-1] < g[:-2]) & (g[1:-1] <= g[2:]) & (g[1:-1] < pk - 25))[0] + 1
        return [float(hf[i]) for i in k]
    null_az = find_nulls(G(hf, 0 * hf))
    null_el = find_nulls(G(np.where(hf > 90, 180.0, 0.0), np.where(hf > 90, 180 - hf, hf)))
    rows.append((n, pk, hpa, hpe, null_az, null_el))
    for c, (g, plane, nulls) in enumerate(((g_az, "Azimuth plane", null_az), (g_el, "Elevation plane", null_el))):
        A = ax[c, j]; rr = np.clip(g, FLOOR, None)
        A.fill(th, rr, color=BLUE, alpha=0.15, lw=0); A.plot(th, rr, color=BLUE, lw=2.2)
        A.set_theta_zero_location("E"); A.set_theta_direction(1)
        A.set_rlim(FLOOR, 15); A.set_rticks([-20, -10, 0, 10]); A.set_yticklabels(["−20", "−10", "0 dBi", "10"], fontsize=15)
        A.set_rlabel_position(null_az[0]); A.grid(color="#d6d6d6", lw=0.7)
        for t in A.get_yticklabels():
            t.set_bbox(dict(fc="white", ec="none", alpha=0.85, pad=1.5)); t.set_zorder(10)
        A.set_xticks(np.radians(TICKS)); A.set_xticklabels([tick_label(t) for t in TICKS], fontsize=15)
        A.tick_params(axis="x", pad=8)
        if c == 0:
            A.set_title(f"{n} elements", fontsize=26, pad=82)
            A.text(0.5, 1.12, f"{pk:.1f} dBi peak, beam {hpa:.0f}° × {hpe:.0f}°", transform=A.transAxes,
                   ha="center", va="bottom", fontsize=19, color=INK)
        if j == 0:
            A.text(-0.25, 0.5, plane, transform=A.transAxes, rotation=90, va="center", ha="center", fontsize=26)
        for nl in nulls:
            for sg in (1, -1):
                A.plot([np.radians(sg * nl)] * 2, [FLOOR, 15], color=INK, lw=1.3, ls="--")
        A.text(0.5, -0.12, "nulls at " + wrap(nulls), transform=A.transAxes, ha="center", va="top", fontsize=19, color=INK,
               linespacing=1.35)
os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out)
tab = os.path.splitext(a.out)[0] + "_nulls.md"
with open(tab, "w") as f:
    f.write("| Elements | Peak gain | Beamwidth (az × el) | Azimuth-plane nulls | Elevation-plane nulls |\n|---|---|---|---|---|\n")
    for n, pk, hpa, hpe, na, ne in rows:
        f.write(f"| {n} | {pk:.1f} dBi | {hpa:.0f}° × {hpe:.0f}° | {fmt(na)} | {fmt(ne)} |\n")
print(open(tab).read())
