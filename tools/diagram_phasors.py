#!/usr/bin/env python3
"""Side-view link diagram (LW1, UAV, LW2) with per-stage values, plus I/Q phasors, at one instant.
  python3 tools/diagram_phasors.py --t 16.772"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--t", type=float, required=True)
ap.add_argument("--config", default="scenario/global.json"); a_ = ap.parse_args()
S = P.Scenario(a_.config); C = P.C
t = S.pl.time_s.iloc[(S.pl.time_s - a_.t).abs().argmin()]
pl, pd = S.pl[S.pl.time_s == t], S.pd[S.pd.time_s == t]
row = lambda df, l, k: df[(df.link == l) & (df.kind == k)].iloc[0]
pt_dbm = S.nodes[S.tx]["tx"]["power_dbm"]; pt = np.sqrt(10 ** ((pt_dbm - 30) / 10))
h = {k: (row(pl, l, k).path_loss_db, row(pd, l, k).phase_deg % 360, row(pd, l, k).distance_m)
     for l, k in [(S.direct_link, "direct"), (S.bi_link, "hop_tx_target"), (S.bi_link, "hop_target_rx")]}
echo = row(pl, S.bi_link, "echo_total"); g_sig = h["hop_tx_target"][0] + h["hop_target_rx"][0] - echo.path_loss_db
dr = row(pl, S.direct_link, "direct"); gtd, grd = float(dr.tx_gain_dbi), float(dr.rx_gain_dbi)        # antenna gains [dBi]
gt1, gr2 = float(echo.tx_gain_dbi), float(echo.rx_gain_dbi); sigma = 10 ** (float(echo.rcs_dbsm) / 10)
gain = lambda L, ph: 10 ** (-L / 20) * np.exp(1j * np.radians(ph))
hd, h1, h2 = (gain(*h[k][:2]) for k in ("direct", "hop_tx_target", "hop_target_rx"))
direct = pt * 10 ** ((gtd + grd) / 20) * hd                                  # antenna gains are real (no phase)
ech = pt * 10 ** (gt1 / 20) * h1 * 10 ** (g_sig / 20) * h2 * 10 ** (gr2 / 20); net = direct + ech
dbm = lambda z: 10 * np.log10(abs(z) ** 2) + 30
deg = lambda z: np.degrees(np.angle(z)) % 360

# ---- geometry in the vertical plane through LW1 and LW2
tr = S.traj[S.traj.time_s == S.traj.time_s.iloc[(S.traj.time_s - t).abs().argmin()]].set_index("node")
p = {n: np.array([tr.loc[n, "x_east_m"], tr.loc[n, "y_north_m"], tr.loc[n, "z_up_m"]]) for n in (S.tx, S.bi, S.tgt)}
u = (p[S.bi] - p[S.tx])[:2]; u /= np.linalg.norm(u)
along = lambda q: float(np.dot((q - p[S.tx])[:2], u))
xs = {n: along(p[n]) for n in p}; zs = {n: p[n][2] for n in p}
fig = plt.figure(figsize=(17, 11))
gsp = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.32, wspace=0.3)
A = fig.add_subplot(gsp[0, :])
A.axhspan(-8, 0, color="0.85"); A.axhline(0, color="0.5", lw=1)
for n, mk, c in [(S.tx, "^", "C0"), (S.bi, "s", "C1")]:
    A.plot([xs[n], xs[n]], [0, zs[n]], color="0.4", lw=3); A.plot(xs[n], zs[n], mk, ms=14, color=c, zorder=5)
A.plot(xs[S.tgt], zs[S.tgt], "*", ms=22, color="C3", mec="k", zorder=5)
def link(n1, n2, color, ls, text, dy):
    A.annotate("", (xs[n2], zs[n2]), (xs[n1], zs[n1]), arrowprops=dict(arrowstyle="->", color=color, lw=2, ls=ls))
    xm, zm = (xs[n1] + xs[n2]) / 2, (zs[n1] + zs[n2]) / 2
    A.text(xm, zm + dy, text, ha="center", va="center", fontsize=9, color=color,
           bbox=dict(facecolor="white", edgecolor=color, alpha=.95, pad=3))
link(S.tx, S.tgt, "C2", "-", f"LW1 → UAV: {h['hop_tx_target'][2]:.2f} m\n−{h['hop_tx_target'][0]:.2f} dB, Δφ {h['hop_tx_target'][1]:.2f}°\nLW1 gain {gt1:+.2f} dBi", 16)
link(S.tgt, S.bi, "C3", "-", f"UAV → LW2: {h['hop_target_rx'][2]:.2f} m\n−{h['hop_target_rx'][0]:.2f} dB, Δφ {h['hop_target_rx'][1]:.2f}°\nLW2 gain {gr2:+.2f} dBi", 16)
link(S.tx, S.bi, "C0", "--", f"direct LW1 → LW2: {h['direct'][2]:.2f} m, −{h['direct'][0]:.2f} dB, Δφ {h['direct'][1]:.2f}°, gains {gtd:+.2f} / {grd:+.2f} dBi", -12)
A.text(xs[S.tx], -4, f"{S.tx}\nTx {pt_dbm:.2f} dBm (4 W)", ha="center", va="top", fontsize=9, color="C0")
A.text(xs[S.bi], -4, f"{S.bi}\ndirect {dbm(direct):.2f} dBm, echo {dbm(ech):.2f} dBm\nnet {dbm(net):.2f} dBm ∠{deg(net):.2f}°",
       ha="center", va="top", fontsize=9, color="C1")
inc = pt_dbm + gt1 - h['hop_tx_target'][0]
A.text(xs[S.tgt], zs[S.tgt] + 9, f"UAV, {zs[S.tgt]:.0f} m AGL\nincident {inc:.2f} dBm, "
       f"RCS {sigma:.3g} m² (+{g_sig:.2f} dB)\nreflected {inc + g_sig:.2f} dBm",
       ha="center", va="bottom", fontsize=9, color="C3")
A.set_xlim(xs[S.tx] - 60, xs[S.bi] + 110); A.set_ylim(-34, zs[S.tgt] + 42)
A.set_xlabel(f"distance along {S.tx} → {S.bi} [m]"); A.set_ylabel("height above ground [m]")
A.set_title(f"Links at t = {t:g} s (side view, vertical scale exaggerated)", fontsize=11); A.grid(alpha=.25)

# ---- phasors: short titles
def arrow(ax, z, color, k, ls="-", lw=2.2):
    ax.annotate("", (z.real * k, z.imag * k), (0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls=ls))
def frame(ax, lim, unit, title):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.axhline(0, color="0.6", lw=.6); ax.axvline(0, color="0.6", lw=.6)
    ax.set_xlabel(f"I [{unit}]"); ax.set_ylabel(f"Q [{unit}]"); ax.set_title(title, fontsize=11)
pol = lambda z, u="": f"{abs(z):.3e}{u} ∠{deg(z):6.2f}°"
a = fig.add_subplot(gsp[1, 0]); arrow(a, pt + 0j, "k", 1)
a.plot([], [], color="k", lw=2, label=f"{pt:.2f} √W ∠0° ({pt_dbm:.2f} dBm)"); frame(a, 2.5, "√W", "Transmitted at LW1")
a.legend(loc="lower left", fontsize=8)
a = fig.add_subplot(gsp[1, 1]); k = 1e5
for z, c, lab in [(hd, "C0", "LW1→LW2"), (h1, "C2", "LW1→UAV"), (h2, "C3", "UAV→LW2")]:
    arrow(a, z, c, k); a.plot([], [], color=c, lw=2, label=f"{lab:8s} {pol(z)}")
frame(a, 4, "×10⁻⁵", "Free-space links"); a.legend(loc="lower left", prop={"family": "monospace", "size": 7.5})
sci = lambda v: int(np.floor(np.log10(v)))
a = fig.add_subplot(gsp[1, 2]); ed = sci(abs(direct)); k = 10.0 ** -ed
arrow(a, direct, "C0", k, lw=3.2); arrow(a, net, "k", k, ls="--", lw=1.5)
for z, c, ls, lab in [(direct, "C0", "-", "direct"), (ech, "C3", "-", "echo"), (net, "k", "--", "net")]:
    a.plot([], [], color=c, lw=2, ls=ls, label=f"{lab:6s} {pol(z, ' √W')}")
sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
frame(a, np.ceil(abs(direct) * k * 1.25 * 2) / 2, f"×10{str(ed).translate(sup)} √W", "Received at LW2 (after antenna gains)"); a.legend(loc="lower left", prop={"family": "monospace", "size": 7.5})
ins = inset_axes(a, width="36%", height="36%", loc="upper left", borderpad=1.4); ee = sci(abs(ech)); kk = 10.0 ** -ee
ins.plot(0, 0, "s", color="C0", ms=7, mfc="none", mew=1.5)
ins.annotate("", (ech.real * kk, ech.imag * kk), (0, 0), arrowprops=dict(arrowstyle="->", color="C3", lw=1.8))
ins.plot(ech.real * kk, ech.imag * kk, "kx", ms=7, mew=1.5)
lim = abs(ech) * kk * 1.5; ins.set_xlim(-lim, lim); ins.set_ylim(-lim, lim); ins.set_aspect("equal"); ins.grid(alpha=.3)
ins.set_title(f"echo at direct tip (×10{str(ee).translate(sup)})", fontsize=7.5); ins.tick_params(labelsize=6.5)
out = f"out/plots/diagram_phasors_t{t:g}.png"; fig.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out)
