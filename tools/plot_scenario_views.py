#!/usr/bin/env python3
"""Top and side view of the scenario: LW1, LW2 and the UAV route, LW1 at the origin.

  python3 tools/plot_scenario_views.py out/trajectories.csv out/results/scenario_views.png
  python3 tools/plot_scenario_views.py out/trajectories.csv out/results/scenario_views_patterns.png \
      --pattern scenario/antennas/tn688_5el_fine.csv --tilt 60.5      # front view to true scale, with the tilted patterns
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms as mtr
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch

ap = argparse.ArgumentParser(); ap.add_argument("src", nargs="?", default="out/trajectories.csv")
ap.add_argument("dst", nargs="?", default="out/results/scenario_views.png")
ap.add_argument("--pattern"); ap.add_argument("--tilt", type=float, default=0.0); ap.add_argument("--name", default="")
A = ap.parse_args(); src, dst = A.src, A.dst
tr = pd.read_csv(src)
l1 = tr[tr.node == "LW1"].iloc[0]; l2 = tr[tr.node == "LW2"].iloc[0]; d = tr[tr.node == "drone"]
o = np.array([l1.x_east_m, l1.y_north_m])
LW1 = np.zeros(2); LW2 = np.array([l2.x_east_m, l2.y_north_m]) - o
h_tow = float(l1.z_up_m)
air = d[d.z_up_m > 0.5]; t_off, t_land = float(air.time_s.min()), float(air.time_s.max())
alt = float(d.z_up_m.max()); cr = d[d.z_up_m > alt - 0.05]; t_c0, t_c1 = float(cr.time_s.min()), float(cr.time_s.max())
TO = np.array([d.iloc[0].x_east_m, d.iloc[0].y_north_m]) - o
LD = np.array([d.iloc[-1].x_east_m, d.iloc[-1].y_north_m]) - o
v = float(np.hypot(cr.vx, cr.vy).median())
base = np.hypot(*(LW2 - LW1)); cruise = np.hypot(*(LD - TO))
to_lw1 = np.hypot(*(TO - LW1)); ld_lw2 = np.hypot(*(LD - LW2))

TEAL, PURP, GRAY, INK, ROTOR = "#0F6E56", "#3C3489", "#5F5E5A", "#2C2C2A", "#CECBF6"


def _tr(ax, xy):                     # shape coordinates in inches, centred on a data point
    return fig.dpi_scale_trans + mtr.ScaledTranslation(xy[0], xy[1], ax.transData)


def quad_top(ax, xy, rot_deg=0.0, arm=0.30, r=0.13):
    """Quadcopter seen from above: X frame, four rotor discs, body."""
    T = _tr(ax, xy)
    for k in range(4):
        a = np.radians(rot_deg + 45 + 90 * k); e = (arm * np.cos(a), arm * np.sin(a))
        ax.add_line(Line2D([0, e[0]], [0, e[1]], transform=T, color=PURP, lw=3.5, solid_capstyle="round", zorder=6, clip_on=False))
        ax.add_patch(Circle(e, r, transform=T, fc=ROTOR, ec=PURP, lw=1.4, zorder=7, clip_on=False))
        ax.add_patch(Circle(e, 0.028, transform=T, fc=PURP, ec="none", zorder=8, clip_on=False))
    ax.add_patch(FancyBboxPatch((-0.09, -0.09), 0.18, 0.18, boxstyle="round,pad=0,rounding_size=0.045", transform=T,
                                fc=PURP, ec=PURP, zorder=9, clip_on=False))


def quad_front(ax, xy, arm=0.32):
    """Quadcopter seen from the front: arms, body, rotor discs on masts, skid legs."""
    T = _tr(ax, xy)
    L = lambda xs, ys, lw: ax.add_line(Line2D(xs, ys, transform=T, color=PURP, lw=lw, solid_capstyle="round", zorder=7, clip_on=False))
    L([-arm, arm], [0, 0], 3.5)
    for sx in (-1, 1):
        L([sx * arm, sx * arm], [0, 0.06], 2.5)
        ax.add_patch(Ellipse((sx * arm, 0.075), 0.32, 0.05, transform=T, fc=ROTOR, ec=PURP, lw=1.4, zorder=8, clip_on=False))
        L([sx * 0.07, sx * 0.13], [-0.05, -0.16], 2.2)
        L([sx * 0.06, sx * 0.20], [-0.16, -0.16], 2.2)
    ax.add_patch(FancyBboxPatch((-0.14, -0.065), 0.28, 0.13, boxstyle="round,pad=0,rounding_size=0.045", transform=T,
                                fc=PURP, ec=PURP, zorder=9, clip_on=False))
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13})
XL = (-540, 70)
w = 0.86; mpi = w * 13 / (XL[1] - XL[0])                            # inches per metre (top view true scale)
YT = (-60, 140)
if A.pattern:                                                         # front view also to true scale
    YF = (-58, 140); FH = 0.9 + (YT[1] - YT[0]) * mpi + 1.1 + (YF[1] - YF[0]) * mpi + 0.8
    fig = plt.figure(figsize=(13, FH))
    ht, hf = (YT[1] - YT[0]) * mpi / FH, (YF[1] - YF[0]) * mpi / FH
    axt = fig.add_axes([0.09, 1 - 0.9 / FH - ht, w, ht]); axs = fig.add_axes([0.09, 0.8 / FH, w, hf])
else:
    fig = plt.figure(figsize=(13, 8.6))
    ht = (YT[1] - YT[0]) * mpi / 8.6
    axt = fig.add_axes([0.09, 0.93 - ht, w, ht]); axs = fig.add_axes([0.09, 0.08, w, 0.93 - ht - 0.19])

# ---- top view (true scale)
u = (LW2 - LW1) / base; ang = np.degrees(np.arctan2(u[1], u[0])) - 180      # text angle along the baseline
ns = -np.array([u[1], -u[0]])                                            # unit normal pointing south
axt.plot(*zip(TO, LD), color=PURP, lw=2.2, zorder=2)
axt.annotate("", LD, TO + 0.92 * (LD - TO), arrowprops=dict(arrowstyle="-|>", color=PURP, lw=2.2, mutation_scale=18))
axt.plot(*TO, "o", ms=9, mfc="white", mec=PURP, mew=2, zorder=4)
axt.plot(*LD, "o", ms=8, color=PURP, zorder=4)
ROLE = {"LW1": "transmits + receives", "LW2": "receives only"}
for p, name, off, ha in ((LW1, "LW1", (10, 0), "left"), (LW2, "LW2", (-10, 0), "right")):
    axt.plot(*p, "s", ms=11, color=TEAL, zorder=5)
    axt.annotate(name, p, xytext=(off[0], 4), textcoords="offset points", ha=ha, va="bottom", fontsize=14,
                 fontweight="bold", color=INK)
    axt.annotate(ROLE[name], p, xytext=(off[0], -4), textcoords="offset points", ha=ha, va="top", fontsize=13, color=INK)
off = 38                                                                  # dimension line, south of the baseline
a, b = LW1 + off * ns, LW2 + off * ns
for p, q in ((LW1, a), (LW2, b)):
    axt.plot(*zip(p + 8 * ns, q + 6 * ns), color=GRAY, lw=0.8)
axt.annotate("", b, a, arrowprops=dict(arrowstyle="<|-|>", color=GRAY, lw=1.1, mutation_scale=14))
m = (a + b) / 2 + 19 * ns
axt.text(*m, f"LW1 to LW2: {base:.1f} m", rotation=ang, rotation_mode="anchor", ha="center", va="center", color=INK)
mid = (TO + LD) / 2 - 14 * ns
axt.text(*mid, f"{alt:.0f} m altitude, {v:.0f} m/s, {cruise:.1f} m in {t_c1 - t_c0:.1f} s",
         rotation=ang, rotation_mode="anchor", ha="center", va="center", color=PURP)
axt.annotate(f"takeoff at {t_off:.0f} s\n{to_lw1:.1f} m from LW1", TO, xytext=(-55, 62), ha="center", va="bottom", color=INK,
             arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8, shrinkB=6))
axt.annotate(f"landing at {t_land:.1f} s\n{ld_lw2:.1f} m from LW2", LD, xytext=(-385, 120), ha="center", va="bottom", color=INK,
             arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8, shrinkB=6))
axt.annotate("N", (40, 125), xytext=(40, 85), ha="center", va="top", fontsize=13, fontweight="bold",
             arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=14))
axt.set_xlim(XL); axt.set_ylim(YT); axt.set_aspect("equal")
XU = -360.0                                                               # where the UAV is drawn (east of LW1)
XUt = -100.0 if A.pattern else XU
quad_top(axt, TO + (XUt - TO[0]) / (LD[0] - TO[0]) * (LD - TO), rot_deg=ang)
axt.set_ylabel("North of LW1 (m)"); axt.set_title("Top view", loc="left")
axt.tick_params(labelbottom=False)

# ---- front view, looking north (height stretched)
x0, x1 = TO[0], LD[0]
axs.axhline(0, color=GRAY, lw=1.2)
for p, name, dx, ha in ((LW1, "LW1", 9, "left"), (LW2, "LW2", -9, "right")):
    axs.plot([p[0], p[0]], [0, h_tow], color=GRAY, lw=3.5, solid_capstyle="butt")
    axs.plot(p[0], h_tow, "s", ms=11, color=TEAL, zorder=5)
    if A.pattern:
        axs.text(p[0], -24, f"{name}, {h_tow:.0f} m\n{ROLE[name]}", ha="center", va="top", fontsize=13, color=INK,
                 linespacing=1.3, fontweight="bold")
    else:
        axs.text(p[0] + dx, h_tow, f"{name}, {h_tow:.0f} m\n{ROLE[name]}", ha=ha, va="center", fontsize=13, color=INK,
                 linespacing=1.3)
if A.pattern:                          # each antenna's elevation-plane pattern in the vertical plane through both towers
    sys.path.insert(0, os.path.dirname(__file__))
    from null_steering import Pattern
    from matplotlib.patches import Arc
    Pt = Pattern(A.pattern); FLOOR, SC = -20.0, 2.8                  # radius = gain above -20 dBi, 2.8 m per dB
    psi = np.arange(-180, 180.01, 0.25)
    gp = np.where(np.abs(psi) <= 90, Pt(0 * psi, psi), Pt(180.0 + 0 * psi, np.sign(psi) * (180 - np.abs(psi))))
    pk, gdip = float(Pt(0.0, 0.0)), float(Pt(0.0, -A.tilt))
    ce = abs(u[0])                                                    # baseline seen from the south: east component
    for p, s_, c in ((LW1, np.sign(LW2[0] - LW1[0]), "#257de0"), (LW2, np.sign(LW1[0] - LW2[0]), "#f47230")):
        eps = np.radians(A.tilt + psi); r = (np.clip(gp, FLOOR, None) - FLOOR) * SC
        xs_, ys_ = p[0] + s_ * ce * r * np.cos(eps), h_tow + r * np.sin(eps)
        axs.fill(xs_, ys_, color=c, alpha=0.13, lw=0, zorder=1); axs.plot(xs_, ys_, color=c, lw=1.8, zorder=2)
        rb = (pk - FLOOR) * SC; e0 = np.radians(A.tilt)
        axs.annotate("", (p[0] + s_ * ce * (rb + 10) * np.cos(e0), h_tow + (rb + 10) * np.sin(e0)),
                     (p[0] + s_ * ce * 8 * np.cos(e0), h_tow + 8 * np.sin(e0)),
                     arrowprops=dict(arrowstyle="-|>", color=c, lw=2, mutation_scale=18), zorder=6)
        axs.text(p[0] + s_ * ce * (rb + 16) * np.cos(e0), h_tow + (rb + 16) * np.sin(e0), f"boresight {A.tilt:g}° up",
                 color=c, ha="center", va="bottom", fontsize=13)
        rd = (gdip - FLOOR) * SC
        axs.plot(p[0] + s_ * ce * rd, h_tow, "o", ms=8, color=c, mec="white", mew=1.4, zorder=7)
    axs.plot([LW1[0], LW2[0]], [h_tow, h_tow], color=INK, lw=1, ls="--", zorder=3)
    axs.text((LW1[0] + LW2[0]) / 2, h_tow - 3, f"line of sight: {gdip:.1f} dBi at both ends".replace("-", "−"),
             ha="center", va="top", fontsize=12.5, color=INK)
axs.plot([x0, x0, x1, x1], [0, alt, alt, 1.5], color=PURP, lw=2.2, solid_joinstyle="round")
axs.annotate("", (x1, 0.3), (x1, 8), arrowprops=dict(arrowstyle="-|>", color=PURP, lw=2.2, mutation_scale=18))
axs.annotate("", ((x0 + x1) / 2 - 8, alt), ((x0 + x1) / 2 + 8, alt), arrowprops=dict(arrowstyle="-|>", color=PURP, lw=2.2, mutation_scale=18))
axs.plot(x0, 0, "o", ms=9, mfc="white", mec=PURP, mew=2, zorder=4); axs.plot(x1, 0, "o", ms=8, color=PURP, zorder=4)
dl = 60 if A.pattern else 8
axs.text(x0 - dl, alt * 0.45 + (52 if A.pattern else 0), f"takeoff\n{t_off:.0f}–{t_c0:.1f} s", ha="right", va="center", color=PURP)
axs.text(x1 + dl, alt * 0.45 + (52 if A.pattern else 0), f"land\n{t_c1:.1f}–{t_land:.1f} s", ha="left", va="center", color=PURP)
axs.text((x0 + x1) / 2, alt + 4, f"{alt:.0f} m altitude, {v:.0f} m/s, {t_c0:.1f}–{t_c1:.1f} s", ha="center", va="bottom", color=PURP)
axs.set_xlim(XL)
if A.pattern:
    axs.set_ylim(YF); axs.set_aspect("equal")
else:
    axs.set_ylim(-4, alt + 20)
quad_front(axs, (-100.0 if A.pattern else XU, alt))
axs.set_xlabel("East of LW1 (m)"); axs.set_ylabel("Height (m)")
axs.set_title("Front view, looking north" + (f", true scale; {A.name} patterns, tilted up {A.tilt:g}°" if A.pattern else ""),
              loc="left")
for ax in (axt, axs):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(np.arange(-500, 51, 50))
fig.savefig(dst, dpi=200, bbox_inches="tight", pad_inches=0.15)
print("wrote", dst)
