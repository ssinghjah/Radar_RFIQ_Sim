#!/usr/bin/env python3
"""Top view and front view of the LW1 and LW2 antenna patterns, drawn around each tower on the site map.
Top view (north up): each antenna's azimuth pattern, drawn flat with its boresight at the antenna bearing.
Front view (from the south, looking north): each antenna's elevation pattern, i.e. the cut in the vertical plane
through LW1 and LW2. With the boresights facing each other and tilted up, this plane holds both boresights and
the elevation nulls that point along the line of sight.
  python3 tools/antenna_top_front.py --config scenario/global.json --out out/results/antenna_top_front.png"""
import argparse, json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from make_scenario import enu_of          # noqa: E402
from null_steering import Pattern         # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="scenario/global.json")
ap.add_argument("--out", default="out/results/antenna_top_front.png"); a = ap.parse_args()
cfg = os.path.dirname(a.config); g = json.load(open(a.config)); o = (g["origin"]["lat_deg"], g["origin"]["lon_deg"]); ground = g["origin"]["alt_m"]
def pos(n):
    w = open(os.path.join(cfg, "trajectories", f"{n}.waypoints")).read().split("\n")[1].split()
    e, nn = enu_of((float(w[8]), float(w[9])), o); return np.array([e, nn, float(w[10]) - ground])
def ant(n):
    j = json.load(open(os.path.join(cfg, "nodes", f"{n}.json")))["rx"]
    return dict(p=pos(n), b=j["antenna_bearing_deg"], t=j.get("antenna_tilt_deg", 0.0))
T = {n: ant(n) for n in ("LW1", "LW2")}
route = [l.split() for l in open(os.path.join(cfg, "trajectories", "drone.waypoints")).read().strip().split("\n")[1:]]
rpts = [np.array(enu_of((float(r[8]), float(r[9])), o)) for r in route if float(r[8]) != 0.0]
cruise = max(float(r[10]) for r in route[1:])
pf = json.load(open(os.path.join(cfg, "nodes", "LW1.json")))["rx"]["antenna_pattern_file"]
pat = Pattern(os.path.normpath(os.path.join(cfg, "nodes", pf)))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
col = {"LW1": BLUE, "LW2": ORANGE}; other = {"LW1": "LW2", "LW2": "LW1"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
bear = lambda d: math.degrees(math.atan2(d[0], d[1])) % 360
scale, floor = 6.0, -30.0                                           # metres per dB above the floor
rad = lambda gdb: (np.clip(gdb, floor, None) - floor) * scale

def axes_of(t):  # antenna frame in ENU: x = boresight, y = left, z = up (as Antenna::fromPattern)
    b, tl = math.radians(t["b"]), math.radians(t["t"])
    h, left, up = np.array([math.sin(b), math.cos(b), 0]), np.array([-math.cos(b), math.sin(b), 0]), np.array([0, 0, 1.0])
    return math.cos(tl) * h + math.sin(tl) * up, left, -math.sin(tl) * h + math.cos(tl) * up
def gain(t, d):  # d: (..., 3) unit ENU directions -> dBi
    x, y, z = axes_of(t)
    return pat(np.degrees(np.arctan2(d @ y, d @ x)), np.degrees(np.arcsin(np.clip(d @ z, -1, 1))))

th = np.radians(np.arange(0, 360.25, 0.5))
curves_top, curves_front = {}, {}
for n, t in T.items():
    r = rad(pat(np.degrees(th), 0 * th))                             # azimuth pattern, flat, about the bearing
    brg = np.radians(t["b"]) - th                                     # pattern az is CCW+, bearings are CW+
    curves_top[n] = (t["p"][0] + r * np.sin(brg), t["p"][1] + r * np.cos(brg))
    d = T[other[n]]["p"] - t["p"]; bo = math.radians(bear(d)); ux, uy = math.sin(bo), math.cos(bo)
    dirs = np.stack([np.cos(th) * ux, np.cos(th) * uy, np.sin(th)], -1)   # vertical plane through both towers
    r = rad(gain(t, dirs)); curves_front[n] = (t["p"][0] + r * dirs[:, 0], t["p"][2] + r * dirs[:, 2])
allx = np.concatenate([c[0] for c in list(curves_top.values()) + list(curves_front.values())])
XL = (min(allx.min(), -40) - 40, max(allx.max(), 40) + 60)
ty = np.concatenate([c[1] for c in curves_top.values()]); YT = (ty.min() - 70, ty.max() + 40)
fz = np.concatenate([c[1] for c in curves_front.values()]); YF = (min(fz.min(), 0) - 90, fz.max() + 30)

fig = plt.figure(figsize=(11, 11 * (YT[1] - YT[0] + YF[1] - YF[0]) / (XL[1] - XL[0]) + 1.6))
gs = fig.add_gridspec(2, 1, height_ratios=[YT[1] - YT[0], YF[1] - YF[0]], hspace=0.2)
A, F = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
circ = np.linspace(0, 2 * np.pi, 240)
def rings(ax, cx, cy):
    for lev in (-20, 0, 10):
        rr = rad(lev); ax.plot(cx + rr * np.cos(circ), cy + rr * np.sin(circ), color="#d0d0d0", lw=0.6, ls=":", zorder=0)
def tower(ax, n, x, y):
    ax.plot(x, y, "^" if n == "LW1" else "s", ms=11, color=col[n], mec="white", mew=1.5, zorder=5)
    ax.annotate(n, (x, y), xytext=(0, -19), textcoords="offset points", ha="center", fontsize=10, fontweight="bold", zorder=6)

# ---- top view
for n, t in T.items():
    xs, ys = curves_top[n]
    A.fill(xs, ys, color=col[n], alpha=0.14, lw=0)
    A.plot(xs, ys, color=col[n], lw=1.6, label=f"{n}: boresight {t['b']:.1f}°, tilted up {t['t']:g}°")
    rb = rad(pat.peak); bb = math.radians(t["b"])
    A.plot([t["p"][0], t["p"][0] + rb * math.sin(bb)], [t["p"][1], t["p"][1] + rb * math.cos(bb)], color=col[n], lw=1, alpha=0.6)
    rings(A, *t["p"][:2])
rp = np.array([[0, 0]] + [p[:2] for p in rpts]); A.plot(rp[:, 0], rp[:, 1], color=INK, lw=2, label=f"UAV route ({cruise:g} m height)")
A.plot(rp[-1, 0], rp[-1, 1], "o", color=INK, ms=7, zorder=6); A.plot(0, 0, "o", mfc="white", mec=INK, ms=8, mew=1.6, zorder=6)
for n, t in T.items(): tower(A, n, *t["p"][:2])
nx = XL[1] - 45; A.annotate("", (nx, YT[1] - 30), (nx, YT[1] - 80), arrowprops=dict(arrowstyle="-|>", color=INK)); A.text(nx, YT[1] - 24, "N", ha="center", fontsize=10)
A.set_title("Top view (north up): azimuth pattern of each antenna", loc="left", fontsize=10.5)
A.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

# ---- front view
for n, t in T.items():
    xs, zs = curves_front[n]
    F.fill(xs, zs, color=col[n], alpha=0.14, lw=0); F.plot(xs, zs, color=col[n], lw=1.6)
    rings(F, t["p"][0], t["p"][2])
    d = T[other[n]]["p"] - t["p"]; bo = math.radians(bear(d)); rb = rad(pat.peak); tl = math.radians(t["t"])
    F.plot([t["p"][0], t["p"][0] + rb * math.cos(tl) * math.sin(bo)], [t["p"][2], t["p"][2] + rb * math.sin(tl)], color=col[n], lw=1, alpha=0.6)
    gl = float(gain(t, d / np.linalg.norm(d)))
    F.annotate(f"{n} elevation null toward {other[n]}\n{t['t']:g}° below boresight, {gl:.1f} dBi",
               (t["p"][0] + 0.06 * d[0], t["p"][2]), xytext=(t["p"][0] + (-150 if n == "LW1" else 140), -60 if n == "LW1" else -120),
               textcoords="data", ha="center", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=col[n], lw=0.9, shrinkA=2, shrinkB=0))
L1, L2 = T["LW1"]["p"], T["LW2"]["p"]
F.plot([L1[0], L2[0]], [L1[2], L2[2]], ls="--", color=MUTED, lw=1, label="line of sight LW1–LW2")
F.axhline(0, color="#9a9a9a", lw=1.2, zorder=1); F.text(XL[1] - 8, 4, "ground", ha="right", va="bottom", fontsize=8.5, color=MUTED)
land = rpts[-1]; fr = np.array([[0, 0], [0, cruise], [land[0], cruise], [land[0], 0]])
F.plot(fr[:, 0], fr[:, 1], color=INK, lw=2, label=f"UAV route (climb to {cruise:g} m, fly west, land)")
F.plot(0, 0, "o", mfc="white", mec=INK, ms=8, mew=1.6, zorder=6); F.plot(land[0], 0, "o", color=INK, ms=7, zorder=6)
for n, t in T.items():
    F.plot([t["p"][0]] * 2, [0, t["p"][2]], color=MUTED, lw=1.5, zorder=2); tower(F, n, t["p"][0], t["p"][2])
F.set_title("Front view (from the south, looking north): elevation pattern in the plane through LW1 and LW2", loc="left", fontsize=10.5)
F.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

for ax, yl, lab in ((A, YT, "North (m)"), (F, YF, "Height above ground (m)")):
    ax.set_aspect("equal"); ax.set_xlim(*XL); ax.set_ylim(*yl); ax.grid(alpha=0.25); ax.set_ylabel(lab)
    ax.set_xlabel("East of take-off point (m)")
fig.text(0.125, 0.045, f"Distance from tower = gain above {floor:g} dBi ({scale:g} m per dB). Dotted rings: −20, 0 and 10 dBi. Thin straight lines: boresights.\n"
         "The top view draws each azimuth pattern flat; in the field both antennas are tilted up as listed.",
         fontsize=8.5, color=MUTED)
os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out, XL, YT, YF)
