#!/usr/bin/env python3
"""Compare the echo_twin Yagi model with the NBS TN 688 Yagi designs (Viezbicke, 1976), simulated with NEC-2.

TN 688 Table 1 (element diameter 0.0085 lambda, reflector 0.2 lambda behind the driven element, lengths in lambda,
gain measured at 400 MHz relative to a half-wave dipole). The driven element (a folded dipole in the report) is
modelled as a straight dipole cut to resonance. Free space, lossless wires, boom along +x, elements along y.

  python3 tools/compare_tn688.py --out out/results/tn688_compare
"""
import argparse, json, os, sys
import numpy as np
from PyNEC import nec_context
sys.path.insert(0, os.path.dirname(__file__))
from make_yagi_pattern import yagi_gain_dbi  # noqa: E402

TN688 = {   # boom: (director spacing, reflector, [directors], measured gain dBd)
    0.4: (0.20, 0.482, [0.424], 7.1),
    0.8: (0.20, 0.482, [0.428, 0.424, 0.428], 9.2),
    1.2: (0.25, 0.482, [0.428, 0.420, 0.420, 0.428], 10.2),
    2.2: (0.20, 0.482, [0.432, 0.415, 0.407, 0.398, 0.390, 0.390, 0.390, 0.390, 0.398, 0.407], 12.25),
    3.2: (0.20, 0.482, [0.428, 0.420, 0.407, 0.398, 0.394, 0.390, 0.386, 0.386, 0.386, 0.386, 0.386, 0.386, 0.386,
                        0.386, 0.386], 13.4),
    4.2: (0.308, 0.475, [0.424, 0.424, 0.420, 0.407, 0.403, 0.398, 0.394, 0.390, 0.390, 0.390, 0.390, 0.390, 0.390], 14.2),
}
RAD, SEG, F_MHZ = 0.0085 / 2, 21, 299.792458            # wavelength = 1 m
STEP = 0.1                                               # pattern step [deg]


def nec_run(boom, drive_len):
    s, lr, dirs, _ = TN688[boom]
    c = nec_context(); g = c.get_geometry()
    xs = [-0.2, 0.0] + [s * (i + 1) for i in range(len(dirs))]
    for tag, (x, L) in enumerate(zip(xs, [lr, drive_len] + dirs), start=1):
        g.wire(tag, SEG, x, -L / 2, 0, x, L / 2, 0, RAD, 1.0, 1.0)
    c.geometry_complete(0); c.fr_card(0, 1, F_MHZ, 0)
    c.ex_card(0, 2, SEG // 2 + 1, 0, 1.0, 0, 0, 0, 0, 0)
    n = int(round(360 / STEP)) + 1
    c.rp_card(0, 1, n, 0, 0, 0, 0, 90.0, 0.0, 0.0, STEP, 0.0, 0.0)          # azimuth plane (theta 90)
    m = int(round(180 / STEP)) + 1
    c.rp_card(0, m, 2, 0, 0, 0, 0, 0.0, 0.0, STEP, 180.0, 0.0, 0.0)         # elevation plane (phi 0 and 180)
    return c


def resonant_drive(boom):
    lo, hi = 0.40, 0.52
    for _ in range(30):
        mid = (lo + hi) / 2
        c = nec_run(boom, mid)                                                 # keep the context alive while reading it
        x = c.get_input_parameters(0).get_impedance()[0].imag
        lo, hi = (mid, hi) if x < 0 else (lo, mid)
    return (lo + hi) / 2


def planes_nec(boom):
    L = resonant_drive(boom); c = nec_run(boom, L)
    z = c.get_input_parameters(0).get_impedance()[0]
    az = np.array(c.get_radiation_pattern(0).get_gain()).reshape(-1)           # phi 0..360
    el = np.array(c.get_radiation_pattern(1).get_gain()).reshape(-1, 2)        # theta 0..180, phi 0 / 180
    return L, z, az, el


def to_polar(az_cut, el_cut):
    """Both cuts on the polar angle -180..180 (0 = boresight) used by plot_yagi_elements.py."""
    ang = np.round(np.arange(-180, 180 + STEP / 2, STEP), 6)
    g_az = np.interp(np.mod(ang, 360), np.arange(len(az_cut)) * STEP, az_cut)
    th = np.arange(el_cut.shape[0]) * STEP                                     # theta from zenith
    e = np.where(np.abs(ang) <= 90, ang, np.sign(ang) * (180 - np.abs(ang)))   # elevation of the direction
    front = np.interp(90 - e, th, el_cut[:, 0]); back = np.interp(90 - e, th, el_cut[:, 1])
    return ang, g_az, np.where(np.abs(ang) <= 90, front, back)


def planes_model(n, d, hw=0.25):
    fa, fe = np.meshgrid(np.linspace(-180, 180, 1441)[:-1], np.linspace(-90, 90, 721))
    pt = np.sum(yagi_gain_dbi(fa, fe, n, d, hw) * np.cos(np.radians(fe))) * np.radians(0.25) ** 2
    G = lambda a, e: 10 * np.log10(4 * np.pi * yagi_gain_dbi(a, e, n, d, hw) / pt + 1e-30)
    ang = np.round(np.arange(-180, 180 + STEP / 2, STEP), 6)
    e = np.where(np.abs(ang) <= 90, ang, np.sign(ang) * (180 - np.abs(ang)))
    return ang, G(ang, 0 * ang), G(np.where(np.abs(ang) > 90, 180.0, 0.0), e)


def metrics(ang, g_az, g_el):
    i0 = np.argmin(np.abs(ang)); pk = float(g_az[i0]); h = ang >= 0
    hp = lambda g: 2 * float(ang[h][np.argmax(g[h] < pk - 3)])
    fb = pk - float(g_az[np.argmin(np.abs(ang - 180))])
    def minima(g):
        a, x = ang[h], g[h]
        k = np.where((x[1:-1] < x[:-2]) & (x[1:-1] <= x[2:]) & (x[1:-1] < pk - 15))[0] + 1
        return [(float(a[i]), float(x[i])) for i in k]
    return dict(peak_dbi=pk, hpbw_az=hp(g_az), hpbw_el=hp(g_el), fb_db=fb, min_az=minima(g_az), min_el=minima(g_el))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/results/tn688_compare"); a = ap.parse_args()
    res = {}
    for boom, (s, lr, dirs, gd) in TN688.items():
        L, z, az, el = planes_nec(boom)
        ang, ga, ge = to_polar(az, el)
        n = len(dirs) + 2
        am, ma, me = planes_model(n, boom / (n - 1))
        res[boom] = dict(elements=n, spacing=s, drive_len=L, z_in=[z.real, z.imag], measured_dbi=gd + 2.15,
                         nec=metrics(ang, ga, ge), model=metrics(am, ma, me))
        np.savez(f"{a.out}_{boom:g}.npz", ang=ang, nec_az=ga, nec_el=ge, model_az=ma, model_el=me)
        r = res[boom]
        print(f"{boom:.1f} lambda, {n:2d} el: measured {r['measured_dbi']:.2f} dBi | NEC {r['nec']['peak_dbi']:.2f} dBi "
              f"{r['nec']['hpbw_az']:.0f}x{r['nec']['hpbw_el']:.0f} F/B {r['nec']['fb_db']:.1f} | model {r['model']['peak_dbi']:.2f} dBi "
              f"{r['model']['hpbw_az']:.0f}x{r['model']['hpbw_el']:.0f} F/B {r['model']['fb_db']:.1f} | drive {L:.4f} Z {z:.1f}", flush=True)
    for n in (4, 6, 8, 10):                                                     # the configurations used in echo_twin
        am, ma, me = planes_model(n, 0.26)
        res[f"model_{n}"] = dict(elements=n, boom=(n - 1) * 0.26, model=metrics(am, ma, me))
        np.savez(f"{a.out}_model{n}.npz", ang=am, model_az=ma, model_el=me)
    json.dump(res, open(f"{a.out}.json", "w"), indent=1)
    print("wrote", f"{a.out}.json")


if __name__ == "__main__":
    main()
