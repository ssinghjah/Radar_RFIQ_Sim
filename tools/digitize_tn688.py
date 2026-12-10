#!/usr/bin/env python3
"""Digitize a measured E-plane (solid) / H-plane (dashed) pattern figure of NBS TN 688 (Viezbicke, 1976).

The figure is a rectangular plot: azimuthal angle -180..180 deg (grid every 30 deg) against normalized response
0..-60 dB (grid every 10 dB). Curves are black; grid lines are grey, so a darkness threshold keeps only the curves.
Each curve is extracted column by column: a coarse guide (read off the figure, a few points per lobe) picks which
dark run in the column belongs to which curve, and the pixel position of that run gives the value. The solid curve
uses the large connected components; the dashed curve uses what is left after the solid curve's pixels are
removed, and is interpolated across the gaps between dashes. Null tips are taken from the deepest pixel.

  python3 tools/digitize_tn688.py --pdf tn688.pdf --page 23 --half top --out out/results/tn688_fig15
"""
import argparse, os, subprocess, tempfile
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator

# coarse guides for Fig. 15 (5-element, 0.8 lambda Yagi): (deg, dB) read off the figure
GUIDE_E = [(-180, -15), (-175, -15.4), (-160, -21.6), (-157, -24.6), (-154, -28.6), (-152, -33.7), (-151, -37.8),
           (-150, -42.7), (-149.5, -44), (-148, -40.2), (-146, -34.8), (-144, -30.5), (-142, -28.3), (-139.6, -25),
           (-129, -23.1), (-119.5, -25), (-106.5, -33.4), (-99.4, -38), (-93, -43), (-91, -45), (-88, -40), (-80, -32),
           (-70, -25.5), (-60, -25), (-50, -18.5), (-40, -11), (-30, -5), (-20, -2), (0, 0), (20, -2), (30, -5),
           (40, -11), (50, -18), (60, -24.5), (70, -25), (80, -32), (87, -42), (89, -45), (92, -42), (100, -31),
           (110, -26), (120, -23), (130, -22.5), (140, -25), (145, -29), (148, -31.5), (151, -28), (160, -19), (170, -16),
           (180, -15)]
GUIDE_H = [(-180, -15), (-175, -15), (-165, -16.5), (-160, -18.1), (-157, -19.7), (-154, -21.7), (-152, -24.2),
           (-150, -28), (-148, -34.5), (-146.5, -44), (-145, -37.5), (-144, -33), (-142, -28.3), (-137, -20.3),
           (-128, -16), (-116, -15.6), (-106, -16), (-90, -15), (-85, -12.8), (-80, -13.5), (-70, -14), (-60, -18),
           (-50, -14), (-40, -8), (-30, -3.5), (-20, -1.5), (0, 0), (20, -1.5), (30, -3.5), (40, -8), (50, -14),
           (60, -17), (70, -13.5), (75, -13), (90, -15), (100, -18), (105, -18.5), (115, -17), (125, -17.5), (140, -24),
           (145, -30), (148, -35), (151, -30), (160, -19), (170, -16), (180, -15)]

ap = argparse.ArgumentParser()
ap.add_argument("--pdf", required=True); ap.add_argument("--page", type=int, required=True)
ap.add_argument("--half", choices=["top", "bottom"], default="top"); ap.add_argument("--out", required=True)
ap.add_argument("--dpi", type=int, default=350); ap.add_argument("--tol_db", type=float, default=2.5)
ap.add_argument("--guides", help="JSON with 'E' and 'H' lists of [deg, dB] (default: the Fig. 15 guides above)")
a = ap.parse_args()
if a.guides:
    import json
    _g = json.load(open(a.guides)); GUIDE_E, GUIDE_H = _g["E"], _g["H"]

tmp = tempfile.mkdtemp()
subprocess.run(["pdftoppm", "-f", str(a.page), "-l", str(a.page), "-r", str(a.dpi), "-gray", "-png", a.pdf, f"{tmp}/p"], check=True)
img = np.array(Image.open(os.path.join(tmp, os.listdir(tmp)[0])).convert("L")).astype(int)
H = img.shape[0] // 2
img = img[:H] if a.half == "top" else img[H:]

# ---- axes from the grey grid lines (13 vertical lines every 30 deg, horizontal lines every 10 dB)
grid = (img > 80) & (img < 160)
cs, rs = grid.sum(0), grid.sum(1)
def peaks(s, n, min_gap):
    idx = []
    for i in np.argsort(s)[::-1]:
        if all(abs(i - j) >= min_gap for j in idx):
            idx.append(int(i))
        if len(idx) == n:
            break
    return np.sort(idx)
vx = peaks(cs, 13, 60)
px_deg = np.polyfit(np.arange(-180, 181, 30), vx, 1)                     # x pixel = p0*deg + p1
hy = np.sort(peaks(rs, 14, 30))                                             # top frame = 0 dB, bottom frame = -60 dB
py_db = np.polyfit([0, -60], [hy[0], hy[-1]], 1)                            # y pixel = q0*dB + q1
X = lambda deg: np.polyval(px_deg, deg); Y = lambda db: np.polyval(py_db, db)
x0, x1 = int(round(X(-180))), int(round(X(180)))
y0, y1 = int(round(Y(0))) - 6, int(round(Y(-60))) + 4
print(f"x: {px_deg[0]:.3f} px/deg, 0 deg at {px_deg[1]:.1f};  y: {-py_db[0]:.3f} px/dB, 0 dB at {py_db[1]:.1f}")

# ---- curve pixels: dark (< 70) inside the plot; large components = solid (with any touching dashes)
m = np.zeros_like(img, bool); m[y0:y1, x0:x1 + 1] = img[y0:y1, x0:x1 + 1] < 70
y3 = int(round(Y(-3))); m[y3 - 3:y3 + 4, :] = False                         # the dashed -3 dB reference line
lab, n = nd.label(m, structure=np.ones((3, 3)))
size = nd.sum(m, lab, np.arange(1, n + 1))
small = np.isin(lab, np.where(size < 220)[0] + 1) & m
big = m & ~small
T = 5.0                                                                    # pen width [px]


def runs(col):
    d = np.diff(np.r_[0, col.astype(int), 0]); s = np.where(d == 1)[0]; e = np.where(d == -1)[0] - 1
    return list(zip(s, e))


def extract(mask, guide):
    gd, gv = np.array(guide).T
    gfun = PchipInterpolator(gd, gv)
    tol = a.tol_db * -py_db[0]
    xs, ys, rr = [], [], []
    for x in range(x0, x1 + 1):
        gy = Y(gfun((x - px_deg[1]) / px_deg[0]))
        best = None
        for r0, r1 in runs(mask[:, x]):
            L = r1 - r0 + 1
            cands = [(r0 + r1) / 2] + ([r0 + T / 2, r1 - T / 2] if L > 2.2 * T else [])
            for c in cands:
                d = abs(c - gy) if not (r0 <= gy <= r1) else 0.0 + abs(c - gy) * 0.2
                if best is None or d < best[0]:
                    best = (d, c, r0, r1)
        if best is not None and best[0] <= tol:
            xs.append(x); ys.append(best[1]); rr.append((best[2], best[3]))
    xs, ys = np.array(xs), np.array(ys)
    ys = nd.median_filter(ys, 5, mode="nearest")
    sm = nd.median_filter(ys, 41, mode="nearest")                          # drop isolated spikes away from nulls
    gy = Y(gfun((xs - px_deg[1]) / px_deg[0]))
    keep = (np.abs(ys - sm) < 0.6 * -py_db[0]) | (gy > Y(-25))
    xs, ys, rr = xs[keep], ys[keep], [r for r, k in zip(rr, keep) if k]
    # null tips: at a local maximum of y (deepest point) use the bottom of the run minus half the pen width
    for i in range(2, len(xs) - 2):
        if ys[i] >= ys[i - 2:i + 3].max() and rr[i][1] - rr[i][0] > 2 * T:
            ys[i] = max(ys[i], rr[i][1] - T / 2)
    return xs, ys


sx, sy = extract(big, GUIDE_E)
rest = m.copy()                                                            # remove the solid curve's pixels
slope = np.gradient(sy, sx)
for x, yc, sl in zip(sx, sy, slope):
    hw = T / 2 * np.hypot(1, sl) + 2
    rest[max(0, int(yc - hw)):int(np.ceil(yc + hw)) + 1, x] = False
hx, hyv = extract(rest | small, GUIDE_H)

deg = np.arange(-180, 180.01, 0.5)
def to_db(xs, ys, guide):
    d = (xs - px_deg[1]) / px_deg[0]; g = (ys - py_db[1]) / py_db[0]
    keep = np.r_[True, np.diff(d) > 0]; d, g = d[keep], g[keep]
    out = PchipInterpolator(d, g)(np.clip(deg, d.min(), d.max()))
    gd, gv = np.array(guide).T                                            # outside the tracked span: the guide
    far = ((deg < d.min() - 3) | (deg > d.max() + 3))                       # short end gaps: hold the edge value
    out = np.where(far, np.interp(deg, gd, gv), out)
    return np.minimum(out, 0.0), d
gE, dE = to_db(sx, sy, GUIDE_E)
# near the peak the dashed curve lies on the solid one (its pixels were removed with the solid's): fill those gaps
hd = (hx - px_deg[1]) / px_deg[0]
sd = (sx - px_deg[1]) / px_deg[0]
fill = []
for sg in (1, -1):                       # from the peak out to the first dash, the dashed curve lies on the solid one
    own = np.sort(np.abs(hd[(hd * sg > 3) & (np.abs(hd) < 40)]))
    first = own[0] if len(own) else 0.0
    fill += [x for x, d in zip(sx, sd) if 0 <= d * sg < first - 0.5]
hx = np.r_[hx, fill]; hyv = np.r_[hyv, [sy[list(sx).index(x)] for x in fill]]
o = np.argsort(hx); hx, hyv = hx[o], hyv[o]
gH, dH = to_db(hx, hyv, GUIDE_H)
for g in (gE, gH):                                 # main lobe is monotonic: remove pen/annotation wiggles there
    i0 = np.argmin(np.abs(deg))
    for sl in (slice(i0, None), slice(i0, None, -1)):
        seg = g[sl]; k = np.searchsorted(np.abs(deg[sl]), 30)
        seg[:k] = np.minimum.accumulate(seg[:k])
gapH = np.max(np.diff(dH)); print(f"E: {len(dE)} columns, {dE.min():.1f}..{dE.max():.1f} deg;  H: {len(dH)} columns, "
                                  f"{dH.min():.1f}..{dH.max():.1f} deg, largest gap {gapH:.1f} deg")
np.savetxt(a.out + "_cuts.csv", np.column_stack([deg, gE, gH]), delimiter=",", fmt="%.2f",
           header="angle_deg,e_plane_db,h_plane_db", comments="")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(18, 8.5))
ax.imshow(img, cmap="gray", vmin=0, vmax=255)
ax.plot(X(deg), Y(gE), color="#E24B4A", lw=0.9, label="E-plane (solid), digitized")
ax.plot(X(deg), Y(gH), color="#1D9E75", lw=0.9, label="H-plane (dashed), digitized")
ax.set_xlim(x0 - 20, x1 + 20); ax.set_ylim(y1 + 20, y0 - 20); ax.legend(loc="lower center", fontsize=13); ax.axis("off")
fig.savefig(a.out + "_overlay.png", dpi=110, bbox_inches="tight")
print("wrote", a.out + "_cuts.csv", a.out + "_overlay.png")
