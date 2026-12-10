#!/usr/bin/env python3
"""Top view (horizontal cut on the site map, north up) and front views (beam cross-section, looking out along
boresight) of the LW1 and LW2 antenna patterns, with the null directions and the UAV route.
  python3 tools/antenna_views.py --config scenario/global.json --out out/results/antenna_views.png"""
import argparse, json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from make_scenario import enu_of          # noqa: E402
from null_steering import Pattern         # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="scenario/global.json")
ap.add_argument("--out", default="out/results/antenna_views.png"); a = ap.parse_args()
cfg = os.path.dirname(a.config); g = json.load(open(a.config)); o = (g["origin"]["lat_deg"], g["origin"]["lon_deg"]); ground = g["origin"]["alt_m"]
def pos(n):
    w = open(os.path.join(cfg, "trajectories", f"{n}.waypoints")).read().split("\n")[1].split()
    e, nn = enu_of((float(w[8]), float(w[9])), o); return np.array([e, nn, float(w[10]) - ground])
def ant(n):
    j = json.load(open(os.path.join(cfg, "nodes", f"{n}.json")))["rx"]
    return dict(p=pos(n), b=j["antenna_bearing_deg"], t=j.get("antenna_tilt_deg", 0.0))
T = {n: ant(n) for n in ("LW1", "LW2")}
def ant_dir(t, d):  # world direction -> (az CW+ from boresight, el above boresight plane) in the antenna frame
    b, tl = math.radians(t["b"]), math.radians(t["t"]); d = d / np.linalg.norm(d)
    h, left, up = np.array([math.sin(b), math.cos(b), 0]), np.array([-math.cos(b), math.sin(b), 0]), np.array([0, 0, 1.0])
    x, z = math.cos(tl) * h + math.sin(tl) * up, -math.sin(tl) * h + math.cos(tl) * up
    return -math.degrees(math.atan2(d @ left, d @ x)), math.degrees(math.asin(np.clip(d @ z, -1, 1)))
route = [l.split() for l in open(os.path.join(cfg, "trajectories", "drone.waypoints")).read().strip().split("\n")[1:]]
rpts = [np.array(enu_of((float(r[8]), float(r[9])), o)) for r in route if float(r[8]) != 0.0]
pf = json.load(open(os.path.join(cfg, "nodes", "LW1.json")))["rx"]["antenna_pattern_file"]
pat = Pattern(os.path.normpath(os.path.join(cfg, "nodes", pf)))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
col = {"LW1": BLUE, "LW2": ORANGE}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
bear = lambda d: math.degrees(math.atan2(d[0], d[1])) % 360
wrap = lambda x: (x + 180) % 360 - 180

fig = plt.figure(figsize=(15, 9.6)); gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.45, wspace=0.18)
# ---- top view: horizontal cut (el = 0) drawn around each tower, radius = gain above -30 dBi
A = fig.add_subplot(gs[:, 0]); A.set_aspect("equal")
scale = 6.0                                                         # metres per dB above the -30 dBi floor
az = np.arange(-180, 180.5, 0.5)
for n, t in T.items():
    gdb = pat(az, 0 * az); r = (np.clip(gdb, -30, None) + 30) * scale; brg = np.radians(az + t["b"])
    xs, ys = t["p"][0] + r * np.sin(brg), t["p"][1] + r * np.cos(brg)
    A.fill(xs, ys, color=col[n], alpha=0.14, lw=0); A.plot(xs, ys, color=col[n], lw=1.6, label=f"{n} pattern, boresight {t['b']:.1f}°")
    for k, rr in ((0, 40 * scale), ):
        A.plot([t["p"][0], t["p"][0] + rr * math.sin(math.radians(t["b"]))], [t["p"][1], t["p"][1] + rr * math.cos(math.radians(t["b"]))], color=col[n], lw=1, ls="-", alpha=0.6)
    for lev in (-20, 0, 10):                                       # reference rings
        rr = (lev + 30) * scale; th = np.linspace(0, 2 * np.pi, 200)
        A.plot(t["p"][0] + rr * np.sin(th), t["p"][1] + rr * np.cos(th), color="#d0d0d0", lw=0.6, ls=":", zorder=0)
L1, L2 = T["LW1"]["p"], T["LW2"]["p"]
for n, other in (("LW1", "LW2"), ("LW2", "LW1")):
    d = T[other]["p"] - T[n]["p"]; off = wrap(bear(d) - T[n]["b"])
    A.annotate(f"{n} toward {other}\n{pat(*ant_dir(T[n], d)):.1f} dBi", T[n]["p"][:2] + 0.12 * d[:2],
               xytext=(T[n]["p"][0] + (-150 if n == "LW1" else 110), -105 if n == "LW1" else -150), textcoords="data", ha="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color=col[n], lw=0.9, shrinkA=2, shrinkB=0))
rp = np.array([[0, 0]] + [p[:2] for p in rpts]); A.plot(rp[:, 0], rp[:, 1], color=INK, lw=2, label="UAV route (50 m height)")
A.plot(rp[-1, 0], rp[-1, 1], "o", color=INK, ms=7); A.plot(0, 0, "o", mfc="white", mec=INK, ms=8, mew=1.6)
for n, mk in (("LW1", "^"), ("LW2", "s")):
    A.plot(*T[n]["p"][:2], mk, ms=11, color=col[n], mec="white", mew=1.5, zorder=5)
    A.annotate(n, T[n]["p"][:2], xytext=(0, -18), textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
A.annotate("", (130, 300), (130, 250), arrowprops=dict(arrowstyle="-|>", color=INK)); A.text(130, 308, "N", ha="center", fontsize=10)
A.text(-590, -235, f"Distance from tower = gain above −30 dBi ({scale:g} m per dB).\nDotted rings: −20, 0 and 10 dBi.", fontsize=8.5, color=MUTED, va="bottom")
A.set_xlim(-600, 190); A.set_ylim(-245, 335); A.grid(alpha=0.25)
A.set_xlabel("East of take-off point (m)"); A.set_ylabel("North (m)")
A.set_title("Top view (north up): horizontal cut at antenna height", loc="left", fontsize=10.5)
A.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
# ---- front views: beam cross-section, looking out along boresight
AZ, EL = np.meshgrid(np.arange(-180, 180.5, 1.0), np.arange(-90, 90.5, 1.0)); G = pat(AZ, EL)
for k, (n, other) in enumerate((("LW1", "LW2"), ("LW2", "LW1"))):
    B = fig.add_subplot(gs[k, 1]); t = T[n]
    im = B.contourf(AZ, EL, G, levels=np.arange(-30, 12.5, 2.5), cmap=SEQ, extend="both")
    B.contour(AZ, EL, G, levels=[pat.peak - 3], colors=[col[n]], linewidths=1.6)
    B.contour(AZ, EL, G, levels=[-20], colors=[INK], linewidths=1, linestyles="--")
    oa, oe = ant_dir(t, T[other]["p"] - t["p"])
    B.plot(oa, oe, "o", ms=9, mfc="white", mec=INK, mew=1.6); B.annotate(f"{other} (null)", (oa, oe), xytext=(8, -14), textcoords="offset points", fontsize=8.5)
    for p in rpts[:1]:
        dd = np.array([p[0], p[1], 50.0]) - t["p"]; ra, re = wrap(bear(dd) - t["b"]), math.degrees(math.atan2(dd[2], math.hypot(dd[0], dd[1])))
    top = B.secondary_xaxis("top"); cp = sorted((wrap(bb - t["b"]), lab) for lab, bb in (("N", 0), ("E", 90), ("S", 180), ("W", 270)))
    top.set_xticks([c[0] for c in cp]); top.set_xticklabels([c[1] for c in cp]); top.tick_params(length=3, colors=MUTED)
    B.set_xlim(-180, 180); B.set_ylim(-90, 90); B.set_xticks(range(-180, 181, 60)); B.set_yticks(range(-90, 91, 30))
    B.set_xlabel("azimuth from boresight (°, + = clockwise)"); B.set_ylabel("elevation (°)")
    B.set_title(f"{n} front view, looking out along boresight {t['b']:.1f}°, tilt {t['t']:g}°", loc="left", fontsize=10.5, pad=20)
    cb = fig.colorbar(im, ax=B, pad=0.02, ticks=[-30, -20, -10, 0, 10]); cb.set_label("gain (dBi)")
fig.text(0.585, 0.035, "Front views: solid line = half-power edge (−3 dB); dashed line = −20 dBi null edge; top letters = compass directions.",
         ha="left", fontsize=8.5, color=MUTED)
os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out)
