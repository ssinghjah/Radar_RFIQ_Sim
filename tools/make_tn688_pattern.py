#!/usr/bin/env python3
"""Build an echo_twin az/el gain table from the measured E- and H-plane cuts of an NBS TN 688 Yagi.

Input: the digitized cuts (angle, E-plane dB, H-plane dB; 0 dB at boresight) from digitize_tn688.py.
The elements are horizontal, so the E-plane cut is the horizontal (azimuth) plane and the H-plane cut is the
vertical plane through boresight. Each cut is made symmetric (power average of the two sides: the report does not
say which side of the H-plane cut is up). Between the two planes the pattern is blended on cones around the boresight:

  G(theta, phi) = G_E(theta) cos^2(phi) + G_H(theta) sin^2(phi)     [dB]

with theta the angle from boresight and phi the angle around the boresight measured from the horizontal plane, so
both measured cuts are reproduced exactly. The peak is set to the measured gain (dBd + 2.15 = dBi).

  python3 tools/make_tn688_pattern.py --cuts out/results/tn688_fig15_cuts.csv --gain-dbd 9.2 \
      -o scenario/antennas/tn688_5el_fine.csv --name "5-element, 0.8 lambda Yagi (NBS TN 688, Fig. 15)"
"""
import argparse
import numpy as np


def sym(deg, g):
    th = np.arange(0, 180.001, 0.5)
    lin = 0.5 * (10 ** (np.interp(th, deg, g) / 10) + 10 ** (np.interp(-th, deg, g) / 10))
    return th, 10 * np.log10(lin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuts", required=True); ap.add_argument("--gain-dbd", type=float, required=True)
    ap.add_argument("-o", "--out", required=True); ap.add_argument("--name", default="NBS TN 688 Yagi")
    ap.add_argument("--step", type=float, default=0.25)
    a = ap.parse_args()
    deg, ge, gh = np.loadtxt(a.cuts, delimiter=",", skiprows=1).T
    th, E = sym(deg, ge); _, Hc = sym(deg, gh)
    E, Hc = E - E[0], Hc - Hc[0]                                          # 0 dB exactly at boresight
    # straight behind, both cuts describe the same direction: bring them to their mean over the last 15 deg
    back = 0.5 * (E[-1] + Hc[-1]); ramp = np.clip((th - 165) / 15, 0, 1)
    E, Hc = E + ramp * (back - E[-1]), Hc + ramp * (back - Hc[-1])
    peak = a.gain_dbd + 2.15

    def gain(az, el):
        az, el = np.radians(az), np.radians(el)
        x, y, z = np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)
        t = np.degrees(np.arccos(np.clip(x, -1, 1)))
        phi = np.arctan2(z, y)
        return peak + np.interp(t, th, E) * np.cos(phi) ** 2 + np.interp(t, th, Hc) * np.sin(phi) ** 2

    AZ, EL = np.meshgrid(np.arange(-180, 180, a.step), np.arange(-90, 90 + a.step / 2, a.step))
    G = gain(AZ, EL)
    w = np.cos(np.radians(EL))
    D = peak - 10 * np.log10(np.sum(10 ** (G / 10) * w) / np.sum(w))          # directivity implied by the blended shape
    hp = lambda c: 2 * th[np.argmax(c < -3)]
    fb = -E[-1]
    with open(a.out, "w") as f:
        f.write(f"# {a.name}: measured E-plane (horizontal) and H-plane (vertical) cuts, digitized\n")
        f.write(f"# blended between the planes as G_E cos^2(phi) + G_H sin^2(phi) around the boresight; peak set to measured "
                f"{a.gain_dbd} dBd = {peak:.2f} dBi\n")
        f.write(f"# peak {peak:.2f} dBi, HPBW {hp(E):.0f} deg (E-plane, az) x {hp(Hc):.0f} deg (H-plane, el), front-to-back "
                f"{fb:.1f} dB; directivity of the blended shape {D:.2f} dBi\n")
        f.write("# az_deg (0 = boresight, CCW +), el_deg (+ up), gain_dbi\n")
        np.savetxt(f, np.column_stack([AZ.ravel(), EL.ravel(), G.ravel()]), fmt=["%g", "%g", "%.3f"], delimiter=", ")
    print(f"wrote {a.out}: peak {peak:.2f} dBi, HPBW {hp(E):.0f} x {hp(Hc):.0f} deg, F/B {fb:.1f} dB, "
          f"directivity of the blended shape {D:.2f} dBi")


if __name__ == "__main__":
    main()
