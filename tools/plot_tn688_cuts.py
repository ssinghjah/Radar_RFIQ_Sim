#!/usr/bin/env python3
"""Measured TN 688 cuts (digitized Fig. 15, 5-element 0.8 lambda Yagi) vs NEC of the same design vs our 4-element model.

  python3 tools/plot_tn688_cuts.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "out/results/"
deg, me, mh = np.loadtxt(R + "tn688_fig15_cuts.csv", delimiter=",", skiprows=1).T
pk = 9.2 + 2.15
nec = np.load(R + "tn688_compare_0.8.npz"); mod = np.load(R + "tn688_compare_model4.npz")
INK, TEAL, BLUE = "#2C2C2A", "#0F6E56", "#257de0"
plt.rcParams.update({"font.size": 16, "axes.titlesize": 20, "axes.labelsize": 17})
fig, ax = plt.subplots(2, 1, figsize=(15, 11.5), sharex=True, gridspec_kw={"hspace": 0.18})
fig.subplots_adjust(top=0.9)
for A, (title, m, key) in zip(ax, (("Azimuth plane (E-plane)", me, "az"), ("Elevation plane (H-plane)", mh, "el"))):
    A.plot(deg, m + pk, color=INK, lw=2.4, label="TN 688 measured (Fig. 15, digitized)")
    A.plot(nec["ang"], nec[f"nec_{key}"], color=TEAL, lw=1.8, ls="--", label="TN 688 design, NEC")
    A.plot(mod["ang"], mod[f"model_{key}"], color=BLUE, lw=1.8, label="Our 4-element model")
    A.set_ylim(-45, 15); A.set_xlim(-180, 180); A.set_xticks(np.arange(-180, 181, 30)); A.set_yticks(np.arange(-40, 11, 10))
    A.grid(color="#d6d6d6", lw=0.7); A.set_ylabel("Gain (dBi)"); A.set_title(title, loc="left")
    A.spines[["top", "right"]].set_visible(False)
ax[1].set_xlabel("Angle from boresight (°)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=16, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.savefig(R + "tn688_measured_cuts.png", dpi=150, bbox_inches="tight"); print("wrote", R + "tn688_measured_cuts.png")
