#!/usr/bin/env python3
"""I/Q phasors at one instant: transmitted at LW1, per-link channel phasors, and the combined signal
at the bistatic receiver.  python3 tools/phasors.py --config scenario/global.json --t 25"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--t", type=float, default=25.0)
a_ = ap.parse_args()
s = P.Scenario(a_.config)
t = s.pl.time_s.iloc[(s.pl.time_s - a_.t).abs().argmin()]
pl, pd = s.pl[s.pl.time_s == t], s.pd[s.pd.time_s == t]
row = lambda df, link, kind: df[(df.link == link) & (df.kind == kind)].iloc[0]
pt_dbm = s.nodes[s.tx]["tx"]["power_dbm"]
amp = lambda dbm: np.sqrt(10 ** ((dbm - 30) / 10))                      # sqrt(W)
gain = lambda loss_db, deg: 10 ** (-loss_db / 20) * np.exp(1j * np.radians(deg))   # amplitude ratio
tx = amp(pt_dbm) + 0j                                                    # input sample I = 1, Q = 0
hd = gain(row(pl, s.direct_link, "direct").path_loss_db, row(pd, s.direct_link, "direct").phase_deg)
h1 = gain(row(pl, s.bi_link, "hop_tx_target").path_loss_db, row(pd, s.bi_link, "hop_tx_target").phase_deg)
h2 = gain(row(pl, s.bi_link, "hop_target_rx").path_loss_db, row(pd, s.bi_link, "hop_target_rx").phase_deg)
e = row(pl, s.bi_link, "echo_total")
g_sigma_db = row(pl, s.bi_link, "hop_tx_target").path_loss_db + row(pl, s.bi_link, "hop_target_rx").path_loss_db - e.path_loss_db
dr = row(pl, s.direct_link, "direct"); gtd, grd = float(dr.tx_gain_dbi), float(dr.rx_gain_dbi)   # antenna gains [dBi], real
gt1, gr2 = float(e.tx_gain_dbi), float(e.rx_gain_dbi)
direct = tx * 10 ** ((gtd + grd) / 20) * hd
echo = tx * 10 ** (gt1 / 20) * h1 * 10 ** (g_sigma_db / 20) * h2 * 10 ** (gr2 / 20)   # reflection: real gain sqrt(4 pi sigma / lambda^2)
comb = direct + echo
pol = lambda z, u="": f"|{abs(z):.3e}|{u} ∠{np.degrees(np.angle(z)):7.2f}°"

def arrow(ax, z, color, k, ls="-", lw=2.2, z0=0j):
    ax.annotate("", (z.real * k + z0.real * k, z.imag * k + z0.imag * k), (z0.real * k, z0.imag * k),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls=ls))

def frame(ax, lim, unit, title):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.axhline(0, color="0.6", lw=.6); ax.axvline(0, color="0.6", lw=.6); ax.grid(alpha=.3)
    ax.set_xlabel(f"I [{unit}]"); ax.set_ylabel(f"Q [{unit}]"); ax.set_title(title, fontsize=10)

fig, ax = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw={"wspace": 0.32})
a = ax[0]; arrow(a, tx, "k", 1)
a.plot([], [], color="k", lw=2, label=f"transmitted: I {tx.real:.2f}, Q {tx.imag:.2f} √W  ({pt_dbm:.2f} dBm)")
frame(a, 2.5, "√W", f"1. Transmitted at {s.tx}\n(input sample I = 1, Q = 0 scaled by √Pt)")
a.legend(loc="lower left", fontsize=8)

a = ax[1]; k = 1e5
for z, c, lab in [(hd, "C0", f"direct {s.tx}→{s.bi}"), (h1, "C2", f"{s.tx}→UAV"), (h2, "C3", f"UAV→{s.bi}")]:
    arrow(a, z, c, k); a.plot([], [], color=c, lw=2, label=f"{lab:12s} {pol(z)}")
frame(a, 4, "×10⁻⁵, amplitude ratio",
      f"2. Link phasors (channel gain = 10^(−PL/20) ∠ −360·f·d/c)\nreflection at UAV adds real gain ×{10 ** (g_sigma_db / 20):.1f} ({g_sigma_db:.2f} dB)")
a.legend(loc="lower left", prop={"family": "monospace", "size": 8})

sci = lambda v: int(np.floor(np.log10(v))); sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
a = ax[2]; ed = sci(abs(direct)); k = 10.0 ** -ed
arrow(a, direct, "C0", k, lw=3.2); arrow(a, comb, "k", k, ls="--", lw=1.5)
a.plot([], [], color="C0", lw=3, label=f"direct   {pol(direct, ' √W')}")
a.plot([], [], color="C3", lw=2, label=f"echo     {pol(echo, ' √W')}")
a.plot([], [], color="k", lw=1.5, ls="--", label=f"combined {pol(comb, ' √W')}")
frame(a, np.ceil(abs(direct) * k * 1.25 * 2) / 2, f"×10{str(ed).translate(sup)} √W",
      f"3. Combined at {s.bi} = direct + echo, after antenna gains\n(echo {20 * np.log10(abs(direct) / abs(echo)):.1f} dB below direct)")
a.legend(loc="lower left", prop={"family": "monospace", "size": 7.5})
ins = inset_axes(a, width="34%", height="34%", loc="upper left", borderpad=2.6)
ee = sci(abs(echo)); kk = 10.0 ** -ee
ins.plot(0, 0, "s", color="C0", ms=8, mfc="none", mew=1.5)
arrow(ins, echo, "C3", kk); ins.plot(echo.real * kk, echo.imag * kk, "kx", ms=8, mew=1.5)
lim = abs(echo) * kk * 1.4; ins.set_xlim(-lim, lim); ins.set_ylim(-lim, lim); ins.set_aspect("equal")
ins.axhline(0, color="0.7", lw=.5); ins.axvline(0, color="0.7", lw=.5); ins.grid(alpha=.3)
ins.set_title(f"at tip of direct: + echo = combined\n(×10{str(ee).translate(sup)} √W)", fontsize=7.5); ins.tick_params(labelsize=7)
fig.suptitle(f"I/Q phasors at t = {t:g} s (Pt = {10 ** ((pt_dbm - 30) / 10):.0f} W; antenna gains: direct {gtd:+.1f} / {grd:+.1f} dBi, "
             f"echo {gt1:+.1f} / {gr2:+.1f} dBi)", fontsize=11)
out = os.path.join(s.figdir, f"phasors_t{t:g}.png"); fig.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out)
print("direct", direct, "echo", echo, "comb", comb, "h1", h1, "h2", h2, "Gsig", g_sigma_db)
