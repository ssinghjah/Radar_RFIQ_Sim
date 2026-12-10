#!/usr/bin/env python3
"""Generate a Yagi-Uda gain pattern table (az_deg, el_deg, gain_dbi) for echo_twin.

Model: N horizontal half-wave dipole elements (along the antenna y axis, i.e. horizontal
polarisation) spaced d along the boom (x = boresight), with an end-fire progressive phase
alpha = k d + f * pi / N between ordinary end-fire (f = 0) and Hansen-Woodyard (f = 1). The
defaults (N = 6, d = 0.26 lambda, f = 0.25) give the typical 6-element Yagi figures: about
10 dBi, 60 deg E-plane / 78 deg H-plane half-power beamwidth and 18 dB front-to-back.
Gain is the numerically normalised directivity (lossless antenna).

  python3 tools/make_yagi_pattern.py -o scenario/antennas/yagi6.csv [--elements 6 --spacing 0.26 --hw 0.25]
"""
import argparse

import numpy as np


def yagi_gain_dbi(az_deg, el_deg, n=6, d=0.26, hw=0.25):
    az, el = np.radians(az_deg), np.radians(el_deg)
    rx, ry = np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)        # direction cosines (x boresight, y dipole axis)
    s = np.sqrt(np.clip(1 - ry ** 2, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        ef = np.where(s > 1e-9, np.cos(np.pi / 2 * ry) / s, 0.0)      # half-wave dipole element factor
    kd = 2 * np.pi * d
    af = sum(np.exp(1j * m * (kd * rx - (kd + hw * np.pi / n))) for m in range(n))
    return np.abs(ef * af) ** 2                                       # radiation intensity (unnormalised)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--elements", type=int, default=6)
    ap.add_argument("--spacing", type=float, default=0.26, help="element spacing [wavelengths]")
    ap.add_argument("--hw", type=float, default=0.25, help="0 = ordinary end-fire, 1 = Hansen-Woodyard")
    ap.add_argument("--step", type=float, default=2.5, help="table resolution [deg]")
    ap.add_argument("--floor", type=float, default=-30.0, help="minimum gain [dBi]")
    a = ap.parse_args()

    # normalisation: total radiated power on a fine grid
    fa, fe = np.meshgrid(np.linspace(-180, 180, 1441)[:-1], np.linspace(-90, 90, 721))
    U = yagi_gain_dbi(fa, fe, a.elements, a.spacing, a.hw)
    p_tot = np.sum(U * np.cos(np.radians(fe))) * np.radians(0.25) ** 2

    def gain(az, el):
        return np.maximum(10 * np.log10(4 * np.pi * yagi_gain_dbi(az, el, a.elements, a.spacing, a.hw) / p_tot + 1e-30),
                          a.floor)

    cut = np.linspace(-180, 180, 7201)
    g_az, g_el = gain(cut, 0 * cut), gain(0 * cut, np.clip(cut, -90, 90))
    peak = gain(0.0, 0.0)
    hp_az = 2 * cut[3600 + np.argmax(g_az[3600:] < peak - 3)]
    hp_el = 2 * cut[3600 + np.argmax(g_el[3600:] < peak - 3)]
    fb = peak - gain(180.0, 0.0)

    az = np.arange(-180, 180, a.step)
    el = np.arange(-90, 90 + a.step / 2, a.step)
    with open(a.out, "w") as f:
        f.write(f"# {a.elements}-element Yagi-Uda, horizontal polarisation: dipole element x end-fire array factor\n")
        f.write(f"# spacing {a.spacing} lambda, phase f={a.hw} (0 ordinary end-fire, 1 Hansen-Woodyard)\n")
        f.write(f"# peak {peak:.2f} dBi, HPBW {hp_az:.0f} deg (E-plane, az) x {hp_el:.0f} deg (H-plane, el), "
                f"front-to-back {fb:.1f} dB\n")
        f.write("# az_deg (0 = boresight, CCW +), el_deg (+ up), gain_dbi\n")
        for e in el:
            for z in az:
                f.write(f"{z:g}, {e:g}, {gain(z, e):.3f}\n")
    print(f"wrote {a.out}: peak {peak:.2f} dBi, HPBW {hp_az:.0f} x {hp_el:.0f} deg, F/B {fb:.1f} dB, "
          f"{len(az)} x {len(el)} grid")


if __name__ == "__main__":
    main()
