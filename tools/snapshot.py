#!/usr/bin/env python3
"""Snapshot at one instant: UAV position, per-link distance / path loss / distance-based phase /
Doppler from the engine logs, and the I/Q received at both receivers over the pulse interval that
starts at that instant.

  python3 tools/snapshot.py --config scenario/global.json --noiseless scenario/global_noiseless.json --t 10
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P          # noqa: E402
from make_scenario import latlon_of  # noqa: E402

C = P.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--noiseless")
    ap.add_argument("--t", type=float, default=10.0)
    a = ap.parse_args()
    s = P.Scenario(a.config, a.noiseless)
    o = s.g["origin"]

    # ---- UAV state at t (the logs hold every step; take the row at t)
    d = s.traj[s.traj.node == s.tgt]
    r = d.iloc[(d.time_s - a.t).abs().argmin()]
    t = r.time_s
    lat, lon = latlon_of(r.x_east_m, r.y_north_m, (o["lat_deg"], o["lon_deg"]))
    print(f"t = {t:.4f} s")
    print(f"UAV ENU: {r.x_east_m:.2f} m E, {r.y_north_m:.2f} m N, {r.z_up_m:.2f} m up (re origin at {o['alt_m']} m MSL)")
    print(f"UAV GPS: {lat:.7f}, {lon:.7f}, {o['alt_m'] + r.z_up_m:.1f} m MSL  |  velocity "
          f"({r.vx:.2f}, {r.vy:.2f}, {r.vz:.2f}) m/s, heading {(90 - r.yaw_deg) % 360:.1f} deg")

    # ---- per-link values at t
    t = s.pl.time_s.iloc[(s.pl.time_s - t).abs().argmin()]   # exact logged step closest to t
    pl = s.pl[s.pl.time_s == t]
    pd = s.pd[s.pd.time_s == t]
    rows = []
    for (_, x), (_, y) in zip(pl.iterrows(), pd.iterrows()):
        assert x.link == y.link and x.kind == y.kind
        tag = "" if x.kind == "direct" else f" [{'mono' if x.tx == x.rx else 'bi'}]"
        name = {"direct": f"direct {x.tx}->{x.rx}", "hop_tx_target": f"hop {x.tx}->{x.target}{tag}",
                "hop_target_rx": f"hop {x.target}->{x.rx}", "echo_total": f"echo {x.link}"}[x.kind]
        rows.append((name, x.distance_m, x.path_loss_db, y.phase_deg, y.doppler_hz, x.rcs_dbsm, x.rx_power_dbm))
    # hop 1 is listed per echo link: each echo has its own reflection instant (light-time correction)
    uniq = rows
    print(f"\n{'link':28s} {'dist [m]':>9s} {'loss [dB]':>9s} {'phase[deg]':>10s} {'Doppler[Hz]':>11s} "
          f"{'RCS[dBsm]':>9s} {'Prx[dBm]':>9s}")
    for n, dist, loss, ph, fd, rcs, prx in uniq:
        f = lambda v, fmt: (fmt % v) if v == v else ""  # noqa: E731 (blank for NaN)
        print(f"{n:28s} {dist:9.2f} {loss:9.2f} {ph:10.2f} {fd:11.2f} {f(rcs, '%9.2f'):>9s} {f(prx, '%9.2f'):>9s}")
    print(f"noise floor kT·F·B: {s.noise_dbm(s.mono):.1f} dBm")
    out_csv = os.path.join(s.figdir, f"snapshot_t{t:g}.csv")
    with open(out_csv, "w") as fh:
        fh.write("link,distance_m,loss_db,phase_deg,doppler_hz,rcs_dbsm,rx_power_dbm\n")
        for row in uniq:
            fh.write(",".join(str(v) if v == v else "" for v in row) + "\n")

    # ---- I/Q over the pulse interval starting at t, at both receivers
    tx = s.nodes[s.tx]["tx"]
    wf, _ = P.sigmf(os.path.normpath(os.path.join(s.nodes[s.tx]["_dir"], tx["iq_file"])))
    fs = tx["sample_rate_hz"]
    on = np.abs(wf[:400000]) > 0
    npri = int(np.nonzero(on[1:] & ~on[:-1])[0][0] + 1)
    pw = np.nonzero(on[:npri])[0][-1] + 1
    n0 = int(round(t * fs))
    tt = np.arange(npri) / fs * 1e6
    fig, ax = plt.subplots(3, 2, figsize=(15, 11), gridspec_kw={"hspace": 0.45, "wspace": 0.25})
    for col, rx in enumerate([s.mono, s.bi]):
        x, _ = P.sigmf(os.path.join(s.out, f"{rx}_rx"))
        y = np.asarray(x[n0:n0 + npri], dtype=np.complex128) * np.sqrt(50) * 1e6       # µV into 50 ohm
        xc, _ = P.sigmf(os.path.join(s.clean_out, f"{rx}_rx")) if s.clean_out else (np.zeros(0, np.complex64), None)
        yc = np.asarray(xc[n0:n0 + npri], dtype=np.complex128) * np.sqrt(50) * 1e6
        if len(yc) < npri:  # noise-free run shorter than t: show zeros there
            yc = np.zeros(npri, complex)
        paths = s.paths_into(rx)
        arr = [(k, float(s.truth(l, k, "distance_m", t)) / C * 1e6, float(s.power(l, k, t))) for l, k in paths]
        for row_i, (sig, lab) in enumerate([(y, "recorded (with noise)"), (yc, "noise-free (same scenario, noise off)")]):
            A = ax[row_i, col]
            A.plot(tt, sig.real, lw=.7, label="I"); A.plot(tt, sig.imag, lw=.7, label="Q")
            if rx == s.bi:
                A.set_yscale("symlog", linthresh=0.05 if row_i else 1.0)
            for i, (k, t0, p) in enumerate(arr):
                A.axvspan(t0, t0 + pw / fs * 1e6, color=f"C{i + 2}", alpha=.15,
                          label=f"{'direct' if k == 'direct' else 'echo'} window")
            A.set_title(f"{rx} ({'monostatic' if rx == s.mono else 'bistatic'}): {lab}", fontsize=10)
            A.set_xlabel("time after t [µs]"); A.set_ylabel("I/Q [µV into 50 Ω]")
            A.grid(alpha=.3); A.legend(fontsize=8, loc="upper right")
        A = ax[2, col]
        A.plot(tt, 10 * np.log10(np.abs(y / np.sqrt(50) / 1e6) ** 2 + 1e-30) + 30, color="0.6", lw=.5, label="recorded")
        A.plot(tt, 10 * np.log10(np.abs(yc / np.sqrt(50) / 1e6) ** 2 + 1e-30) + 30, color="C3", lw=1, label="noise-free")
        A.axhline(s.noise_dbm(rx), color="k", ls="--", lw=1, label="noise floor")
        for i, (k, t0, p) in enumerate(arr):
            A.axvspan(t0, t0 + pw / fs * 1e6, color=f"C{i + 2}", alpha=.15)
            A.text(t0 + pw / fs * 1e6 + 1, p, f"{'direct' if k == 'direct' else 'echo'} {p:.1f} dBm @ {t0:.2f} µs",
                   fontsize=8, va="center", color=f"C{i + 2}", bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
        A.set_ylim(min(p for _, _, p in arr) - 15, max(s.noise_dbm(rx), max(p for _, _, p in arr)) + 12)
        A.set_title(f"{rx}: instantaneous power", fontsize=10)
        A.set_xlabel("time after t [µs]"); A.set_ylabel("|x|² [dBm]"); A.grid(alpha=.3); A.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Received I/Q over one pulse interval at t = {t:g} s (0 dBi omni antennas, Pt = 4 W); "
                 f"UAV at {lat:.6f}, {lon:.6f}, {o['alt_m'] + r.z_up_m:.0f} m MSL ({r.z_up_m:.0f} m AGL)", fontsize=10)
    out_png = os.path.join(s.figdir, f"snapshot_t{t:g}.png")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print("wrote", out_png, out_csv)


if __name__ == "__main__":
    main()
