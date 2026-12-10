#!/usr/bin/env python3
"""Steer a pattern null of each tower's antenna at the other tower (direct-path suppression) and map
where a UAV can be detected: monostatic at LW1 (Tx+Rx) and bistatic at LW2 (Rx).

For each tower the boresight is set to (bearing to the other tower) -/+ delta, where delta is a null of
the antenna's azimuth cut. Every combination is scored on a horizontal grid at one UAV height:
  P_mono = Pt + 2 G1 + 2 FSPL(R1) + G_sigma,   P_bi = Pt + G1 + G2 + FSPL(R1) + FSPL(R2) + G_sigma
  SNR    = P - kTFB + G_proc  (matched filter x Hann-windowed CPI, as in plot_results.py)
A bistatic detection also needs the echo outside the direct-path range cell: R1 + R2 - L >= c/B.

  python3 tools/null_steering.py --config scenario/global.json --pattern scenario/antennas/yagi6.csv
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from make_scenario import enu_of  # noqa: E402

C = 299792458.0


class Pattern:  # bilinear (az wrap, el clamp) lookup, the same as AzElTable::valueDb
    def __init__(self, path):
        t = np.loadtxt(path, delimiter=",", comments="#")
        self.az = np.unique(t[:, 0]); self.el = np.unique(t[:, 1])
        self.g = t[:, 2].reshape(len(self.el), len(self.az))
        self.peak = self.g.max()

    def __call__(self, az, el):
        az = (np.asarray(az, float) + 180) % 360 - 180
        el = np.clip(np.asarray(el, float), self.el[0], self.el[-1])
        da = self.az[1] - self.az[0]
        fa = (az - self.az[0]) / da; i0 = np.floor(fa).astype(int); wa = fa - i0
        i0 %= len(self.az); i1 = (i0 + 1) % len(self.az)
        fe = np.interp(el, self.el, np.arange(len(self.el))); j0 = np.clip(np.floor(fe).astype(int), 0, len(self.el) - 2)
        we = fe - j0; j1 = j0 + 1
        g = self.g
        return ((1 - we) * ((1 - wa) * g[j0, i0] + wa * g[j0, i1]) + we * ((1 - wa) * g[j1, i0] + wa * g[j1, i1]))

    def nulls(self, below=-25.0):  # centres of the null regions of the el = 0 cut, 0..180 deg
        cut = self(self.az, 0 * self.az); a = self.az
        out, run = [], []
        for x, v in zip(a, cut):
            if 0 <= x <= 180 and v <= below: run.append(x)
            elif run: out.append(float(np.mean(run))); run = []
        if run: out.append(float(np.mean(run)))
        return out


def gain_toward(pat, bore_deg, src, dst):  # pattern gain of an antenna at src (boresight bearing) toward dst
    d = dst - src[:, None, None] if dst.ndim == 3 else dst - src
    bear = np.degrees(np.arctan2(d[0], d[1]))
    el = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
    return pat(bear - bore_deg, el)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="scenario/global.json")
    ap.add_argument("--pattern", default="scenario/antennas/yagi6.csv"); ap.add_argument("--h", type=float, default=50.0)
    ap.add_argument("--rcs", type=float, default=0.073); ap.add_argument("--snr", type=float, default=13.0)
    ap.add_argument("--out", default="out/plots"); a = ap.parse_args()
    cfg_dir = os.path.dirname(a.config); g = json.load(open(a.config))
    o = (g["origin"]["lat_deg"], g["origin"]["lon_deg"]); ground = g["origin"]["alt_m"]
    nodes = {n: json.load(open(os.path.join(cfg_dir, "nodes", f"{n}.json"))) for n in ("LW1", "LW2")}
    pos = {}
    for n in ("LW1", "LW2"):
        wp = open(os.path.join(cfg_dir, "trajectories", f"{n}.waypoints")).read().split("\n")[1].split()
        e, nn = enu_of((float(wp[8]), float(wp[9])), o); pos[n] = np.array([e, nn, float(wp[10]) - ground])
    tx = nodes["LW1"]["tx"]; f = tx["frequency_hz"]; lam = C / f; pt = tx["power_dbm"]
    nf = nodes["LW2"]["rx"].get("noise_figure_db", 5); fs = nodes["LW2"]["rx"]["sample_rate_hz"]
    noise = -174 + nf + 10 * np.log10(fs)
    n_mf, cpi = 40, 128; w = np.hanning(cpi)
    g_proc = 10 * np.log10(n_mf * w.sum() ** 2 / (w ** 2).sum())
    g_sig = 10 * np.log10(4 * np.pi * a.rcs / lam ** 2); dres = C / 3.2e6
    fspl = lambda r: 20 * np.log10(lam / (4 * np.pi * r))
    p1, p2 = pos["LW1"], pos["LW2"]; L = np.linalg.norm(p2 - p1)
    b12 = math.degrees(math.atan2(*(p2 - p1)[:2])) % 360; b21 = (b12 + 180) % 360
    pat = Pattern(a.pattern); nulls = pat.nulls()
    print(f"LW1->LW2 {L:.1f} m, bearing {b12:.2f} deg; pattern peak {pat.peak:.2f} dBi, nulls at +/-{nulls} deg")
    print(f"noise {noise:.1f} dBm, processing gain {g_proc:.1f} dB, G_sigma {g_sig:.2f} dB (sigma {a.rcs} m^2), "
          f"detection: post-processing SNR >= {a.snr} dB")

    xs = np.arange(-1000, 520, 5.0); ys = np.arange(-700, 820, 5.0)
    X, Y = np.meshgrid(xs, ys); U = np.stack([X, Y, np.full_like(X, a.h)])
    R1 = np.linalg.norm(U - p1[:, None, None], axis=0); R2 = np.linalg.norm(U - p2[:, None, None], axis=0)
    excess = R1 + R2 - L; cell = 25.0 / 1e6

    def evaluate(bore1, bore2):
        if bore1 is None:  # omni reference
            G1 = G2 = np.zeros_like(R1); dpi_g = 0.0
        else:
            G1 = gain_toward(pat, bore1, p1, U); G2 = gain_toward(pat, bore2, p2, U)
            dpi_g = float(gain_toward(pat, bore1, p1, p2) + gain_toward(pat, bore2, p2, p1))
        snr_m = pt + 2 * G1 + 2 * fspl(R1) + g_sig - noise + g_proc
        snr_b = pt + G1 + G2 + fspl(R1) + fspl(R2) + g_sig - noise + g_proc
        dpi = pt + dpi_g + fspl(L)
        det_m = snr_m >= a.snr; det_b = (snr_b >= a.snr) & (excess >= dres)
        return dict(snr_m=snr_m, snr_b=snr_b, dpi=dpi, A_m=det_m.sum() * cell, A_b=det_b.sum() * cell,
                    A_both=(det_m & det_b).sum() * cell, G1=G1, G2=G2)

    rows = [("omni 0 dBi", None, None, evaluate(None, None))]
    for d1 in nulls:
        for s1 in (+1, -1):
            for d2 in nulls:
                for s2 in (+1, -1):
                    bore1, bore2 = (b12 - s1 * d1) % 360, (b21 + s2 * d2) % 360
                    rows.append((f"LW1 null {d1:g}, LW2 null {d2:g}", bore1, bore2, evaluate(bore1, bore2)))
    print(f"\n{'configuration':28s} {'LW1 bore':>8s} {'LW2 bore':>8s} {'DPI dBm':>8s} {'DPI-noise':>9s} "
          f"{'mono km2':>8s} {'bi km2':>7s} {'both km2':>8s}")
    best = sorted(rows[1:], key=lambda r: -r[3]["A_both"])
    for lab, b1, b2, r in [rows[0]] + best[:8]:
        print(f"{lab:28s} {('-' if b1 is None else f'{b1:7.1f}'):>8s} {('-' if b2 is None else f'{b2:7.1f}'):>8s} "
              f"{r['dpi']:8.1f} {r['dpi'] - noise:9.1f} {r['A_m']:8.3f} {r['A_b']:7.3f} {r['A_both']:8.3f}")
    json.dump([dict(label=l, lw1_bore=b1, lw2_bore=b2, dpi_dbm=r["dpi"], A_mono=r["A_m"], A_bi=r["A_b"], A_both=r["A_both"])
               for l, b1, b2, r in [rows[0]] + best], open(os.path.join(a.out, "null_steering.json"), "w"), indent=1)
    np.savez(os.path.join(a.out, "null_steering_grid.npz"), xs=xs, ys=ys, p1=p1, p2=p2, h=a.h, snr=a.snr, dres=dres,
             nulls=nulls, b12=b12, **{f"{k}_{i}": v for i, (_, b1, b2, r) in enumerate([rows[0]] + best[:3])
                                     for k, v in (("snr_m", r["snr_m"]), ("snr_b", r["snr_b"]))},
             bores=np.array([[np.nan, np.nan]] + [[b1, b2] for _, b1, b2, _ in best[:3]]),
             labels=np.array([rows[0][0]] + [l for l, *_ in best[:3]]),
             dpis=np.array([rows[0][3]["dpi"]] + [r["dpi"] for *_, r in best[:3]]), excess=excess)


if __name__ == "__main__":
    main()
