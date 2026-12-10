#!/usr/bin/env python3
"""Direct-path power received at LW2 from LW1 against the up-tilt of both antennas (boresights facing each other).

  P = Pt + G_LW1(0, -tilt) + G_LW2(0, -tilt) - FSPL(baseline)
  python3 tools/plot_direct_vs_tilt.py --out out/results/direct_vs_tilt.png
"""
import argparse, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from null_steering import Pattern  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/results/direct_vs_tilt.png")
ap.add_argument("--baseline", type=float, default=460.49); ap.add_argument("--pt-dbm", type=float, default=36.0206)
ap.add_argument("--fc", type=float, default=3.5e9); a = ap.parse_args()
lam = 299792458.0 / a.fc
fspl = 20 * math.log10(4 * math.pi * a.baseline / lam)
iso = a.pt_dbm - fspl
noise = -174 + 5 + 10 * math.log10(4e6)                                  # per sample, NF 5 dB, 4 MHz
t = np.arange(0, 90.001, 0.25)
R = "scenario/antennas/"
curves = [("5-element Yagi (TN 688, measured)", R + "tn688_5el_fine.csv", "#2C2C2A", 2.8, "-"),
          ("6-element Yagi (TN 688, measured)", R + "tn688_6el_fine.csv", "#1D9E75", 1.6, "-"),
          ("12-element Yagi (TN 688, measured)", R + "tn688_12el_fine.csv", "#D85A30", 1.6, "-"),
          ("4-element Yagi (idealized model)", R + "yagi4_fine.csv", "#257de0", 1.6, "--")]
plt.rcParams.update({"font.size": 15, "axes.labelsize": 16})
fig, ax = plt.subplots(figsize=(13, 7.5))
for name, f, c, lw, ls in curves:
    P = Pattern(f); p = iso + 2 * P(0 * t, -t)
    ax.plot(t, p, color=c, lw=lw, ls=ls, label=name, zorder=3 if lw > 2 else 2)
    if "5-element" in name:
        i = int(np.argmin(p)); best = (t[i], p[i]); p0 = p[0]
ax.axhline(iso, color="#888780", lw=1.4, ls=":", label=f"Isotropic antennas ({iso:.1f} dBm)")
ax.axhline(noise, color="#888780", lw=1.4, ls="-.", label=f"Noise per sample ({noise:.0f} dBm)")
ax.plot(*best, "o", ms=10, color="#2C2C2A", zorder=5)
ax.annotate(f"5-element minimum: {best[1]:.1f} dBm at {best[0]:g}°", best, xytext=(best[0] - 44, best[1] - 26),
            fontsize=15, arrowprops=dict(arrowstyle="-", color="#2C2C2A", lw=1))
ax.set_xlim(0, 90); ax.set_ylim(-160, -30); ax.set_xticks(np.arange(0, 91, 10))
ax.set_xlabel("Up-tilt of both antennas (°)"); ax.set_ylabel("Direct-path power at LW2 (dBm)")
ax.grid(color="#e2e2e2", lw=0.7); ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower left", fontsize=13.5, frameon=False)
ax.set_title(f"LW1 → LW2 direct path, {a.baseline:.0f} m, {a.pt_dbm:.0f} dBm transmitted, free-space loss {fspl:.1f} dB",
             loc="left", fontsize=16)
fig.savefig(a.out, dpi=150, bbox_inches="tight")
print("wrote", a.out, f"iso {iso:.2f} dBm, 5-el at 0 deg {p0:.1f} dBm, min {best[1]:.2f} dBm at {best[0]:g} deg")
