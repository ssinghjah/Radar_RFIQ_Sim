#!/usr/bin/env python3
"""Sweep UAV altitude and antenna tilt for the LW1 -> LW2 landing route; run the twin and process its I/Q.

For each (altitude, tilt) it builds a scenario copy (both towers: same Yagi pattern, boresights facing each other,
the given tilt up; UAV climbs to the altitude, flies to LW2 and lands), runs echo_twin, processes every 128-pulse
block of both receivers (matched filter + Hann-windowed Doppler FFT, as plot_results.py) and compares the strongest
cell of each block with the engine's logged echo.

A block counts as a detection when its strongest cell is at least --snr dB above the noise and lies within one
resolution cell of the logged echo (path c/B = 93.7 m, i.e. 46.8 m of range at LW1; Doppler 78 Hz). At LW2 the
logged echo must also be stronger than the direct signal, otherwise that cell is the direct path, not the echo.
LW2 is also evaluated with the zero-Doppler canceller (columns lw2c_*), where that last condition is dropped.
--pattern isotropic removes the pattern files (0 dBi at both towers).
The detected share is over the blocks from take-off to touchdown. Errors (measured minus logged) are over the
detected blocks, leaving out blocks where the logged Doppler changes by more than 20 Hz within the block (turns).

  python3 tools/sweep_tilt_alt.py --pattern scenario/antennas/yagi4_fine.csv --alts 50 60 70 80 90 100 \
      --tilts 0 20 40 60 80.75 --work /home/claude/sweep4 --out out/results/sweep_yagi4.csv --jobs 2
"""
import argparse, json, math, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import plot_results as P  # noqa: E402
C = 299792458.0
# processing variants scored on the same recording: (column prefix, range window, Doppler window)
#   ""     : assignment-style - Hamming range weighting across the swept band, no slow-time window
#   "old_" : the earlier processing - plain matched filter, Hann window before the Doppler FFT
PROCESSING = [("", "hamming", None), ("old_", None, "hann")]


def build(scn, run, pattern, alt, tilt, duration):
    os.makedirs(os.path.join(run, "nodes"), exist_ok=True); os.makedirs(os.path.join(run, "trajectories"), exist_ok=True)
    for d in ("antennas", "waveforms", "rcs"):
        if not os.path.exists(os.path.join(run, d)):
            os.symlink(os.path.join(scn, d), os.path.join(run, d))
    g = json.load(open(os.path.join(scn, "global.json")))
    g["simulation"]["duration_s"] = duration; g["simulation"]["output_dir"] = "out"
    g["nodes"] = ["nodes/LW1.json", "nodes/LW2.json", "nodes/drone.json"]
    json.dump(g, open(os.path.join(run, "global.json"), "w"), indent=2)
    for n in ("LW1", "LW2"):
        shutil.copy(os.path.join(scn, "trajectories", f"{n}.waypoints"), os.path.join(run, "trajectories"))
        j = json.load(open(os.path.join(scn, "nodes", f"{n}.json")))
        for k in ("tx", "rx"):
            if j.get(k) and "antenna_pattern_file" in j[k]:
                if pattern == "isotropic":                        # 0 dBi everywhere; bearing and tilt unused
                    del j[k]["antenna_pattern_file"]
                else:
                    j[k]["antenna_pattern_file"] = os.path.relpath(pattern, os.path.join(run, "nodes"))
                j[k]["antenna_tilt_deg"] = tilt
        json.dump(j, open(os.path.join(run, "nodes", f"{n}.json"), "w"), indent=2)
    shutil.copy(os.path.join(scn, "nodes", "drone.json"), os.path.join(run, "nodes"))
    lines = open(os.path.join(scn, "trajectories", "drone.waypoints")).read().strip().split("\n")
    out = [lines[0]]
    for l in lines[1:]:
        f = l.split()
        if f[0] != "0" and f[3] in ("22", "16") and float(f[10]) > 0: f[10] = f"{alt:.1f}"   # item 0 is home (MSL)
        out.append("\t".join(f))
    open(os.path.join(run, "trajectories", "drone.waypoints"), "w").write("\n".join(out) + "\n")


def evaluate(run, snr_thr, step):
    out = os.path.join(run, "out")
    nodes = {}
    for n in ("LW1", "LW2"):
        j = json.load(open(os.path.join(run, "nodes", f"{n}.json"))); j["_dir"] = os.path.join(run, "nodes"); nodes[n] = j
    s = SimpleNamespace(nodes=nodes, tx="LW1", out=out)
    pdd = pd.read_csv(os.path.join(out, "phase_doppler.csv"), usecols=["time_s", "link", "kind", "distance_m", "doppler_hz"])
    pl = pd.read_csv(os.path.join(out, "path_loss.csv"), usecols=["time_s", "link", "kind", "rx_power_dbm"])
    tr = pd.read_csv(os.path.join(out, "trajectories.csv"), usecols=["time_s", "node", "z_up_m"])
    dz = tr[tr.node == "drone"]; up = dz[dz.z_up_m > 0.5].time_s
    t_land = float(up.max()) if len(up) else float(dz.time_s.max())
    direct = pl[(pl.link == "LW1->LW2") & (pl.kind == "direct")]
    L = float(pdd[(pdd.link == "LW1->LW2") & (pdd.kind == "direct")].distance_m.iloc[0])
    res = {"t_land": t_land, "uav_max_z_m": float(dz.z_up_m.max()), "direct_dbm": float(direct.rx_power_dbm.median())}
    combos = [(pre, rx, link, cancel, rw, dw) for pre, rw, dw in PROCESSING
              for rx, link, cancel in (("LW1", "LW1->drone->LW1", False), ("LW2", "LW1->drone->LW2", False),
                                       ("LW2", "LW1->drone->LW2", True))]
    for pre, rx, link, cancel, rw, dw in combos:
        p = P.Processor(s, rx, 128, 48, cancel, range_window=rw, doppler_window=dw)
        nf = nodes[rx]["rx"].get("noise_figure_db", 5.0); fs = p.fs
        sig2 = 10 ** ((-174 + nf + 10 * math.log10(fs) - 30) / 10)
        noise_rd = sig2 * p.filt_energy * np.sum(p.win ** 2)
        lag_min = 0 if rx == "LW1" else max(1, int(L / C * fs) - 1)
        i0 = int(lag_min * p.up)
        tb = p.cpi * p.pri
        blocks = [c for c in range(0, p.ncpi, step) if (c + 0.5) * tb <= t_land]
        e = pdd[(pdd.link == link) & (pdd.kind == "echo_total")]
        ep = pl[(pl.link == link) & (pl.kind == "echo_total")]
        tru = lambda col, t: np.interp(t, e.time_s.values, e[col].values)
        rows = []
        for c in blocks:
            R = np.abs(p.rd(c)) ** 2
            Lm = 10 * np.log10(R + 1e-40)
            d, r = np.unravel_index(np.argmax(R[:, i0:]), R[:, i0:].shape); r += i0
            ref = lambda a, b, cc: (0.5 * (a - cc) / (a - 2 * b + cc)) if (a - 2 * b + cc) != 0 else 0.0
            dr = ref(Lm[d, r - 1], Lm[d, r], Lm[d, r + 1]) if 0 < r < Lm.shape[1] - 1 else 0.0
            dd = ref(Lm[d - 1, r], Lm[d, r], Lm[d + 1, r]) if 0 < d < Lm.shape[0] - 1 else 0.0
            path_m = (p.lags[r] + dr / p.up) / fs * C
            f_m = p.fd[d] + dd * (p.fd[1] - p.fd[0])
            tc = (c + 0.5) * tb
            rows.append((tc, path_m, f_m, 10 * math.log10(R[d, r] / noise_rd), tru("distance_m", tc), tru("doppler_hz", tc),
                         abs(tru("doppler_hz", (c + 1) * tb) - tru("doppler_hz", c * tb)),
                         float(np.interp(tc, ep.time_s.values, ep.rx_power_dbm.values)),
                         float(np.interp(tc, direct.time_s.values, direct.rx_power_dbm.values))))
        a = np.array(rows)
        tc, pm, fm, snr, pt, ft, fchg, echo_dbm, dir_dbm = a.T
        noise_dbm = -174 + nf + 10 * math.log10(fs)
        gproc = 10 * math.log10(p.mf_peak ** 2 / p.filt_energy * np.sum(p.win) ** 2 / np.sum(p.win ** 2))
        snr_exp = echo_dbm - noise_dbm + gproc
        det = (snr >= snr_thr) & (np.abs(pm - pt) <= C / 3.2e6) & (np.abs(fm - ft) <= 78.0)
        if rx == "LW2" and not cancel:                            # without the canceller the direct path must be weaker
            det &= echo_dbm > dir_dbm
        good = det & (fchg <= 20.0)
        scale = 0.5 if rx == "LW1" else 1.0                       # LW1: range = path / 2
        er, ef = (pm - pt)[good] * scale, (fm - ft)[good]
        k = pre + rx.lower() + ("c" if cancel else "")
        res.update({f"{k}_detected_pct": 100 * det.mean(), f"{k}_expected_pct": 100 * (snr_exp >= snr_thr).mean(),
                    f"{k}_blocks": int(len(det)), f"{k}_err_blocks": int(good.sum()),
                    f"{k}_range_err_mean": float(er.mean()) if len(er) else None, f"{k}_range_err_std": float(er.std()) if len(er) else None,
                    f"{k}_dop_err_mean": float(ef.mean()) if len(ef) else None, f"{k}_dop_err_std": float(ef.std()) if len(ef) else None})
        np.save(os.path.join(run, f"blocks_{k.upper()}.npy"), np.column_stack([a, det, good]))
    return res


def job(args):
    scn, work, pattern, alt, tilt, snr, step, eng, keep = args
    run = os.path.join(work, f"H{alt:g}_T{tilt:g}")
    t0 = time.time()
    dur = math.ceil(42.07 + alt / 4.0 + 1.0)                      # climb + 420.7 m at 10 m/s + descent, plus 1 s
    build(scn, run, pattern, alt, tilt, dur)
    with open(os.path.join(run, "engine.log"), "w") as lg:
        subprocess.run([eng, os.path.join(run, "global.json")], stdout=lg, stderr=subprocess.STDOUT, check=True)
    res = evaluate(run, snr, step)
    if not keep:
        for f in os.listdir(os.path.join(run, "out")):
            if f.endswith(".sigmf-data") or f in ("path_loss.csv", "phase_doppler.csv"):
                os.remove(os.path.join(run, "out", f))
    res.update(alt_m=alt, tilt_deg=tilt, seconds=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(run, "result.json"), "w"), indent=1)
    print(f"done H{alt:g} T{tilt:g}: LW1 {res['lw1_detected_pct']:.0f}%  LW2 {res['lw2_detected_pct']:.0f}%  "
          f"LW2 canceller {res['lw2c_detected_pct']:.0f}%  ({res['seconds']} s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=os.path.join(ROOT, "scenario", "global.json"))
    ap.add_argument("--pattern", required=True); ap.add_argument("--alts", type=float, nargs="+", required=True)
    ap.add_argument("--tilts", type=float, nargs="+", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--snr", type=float, default=13.0)
    ap.add_argument("--step", type=int, default=1, help="process every n-th block"); ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--keep", action="store_true", help="keep the I/Q recordings")
    a = ap.parse_args()
    scn = os.path.dirname(os.path.abspath(a.config)); pattern = a.pattern if a.pattern == "isotropic" else os.path.abspath(a.pattern)
    eng = os.path.join(ROOT, "build", "echo_twin")
    todo = [(scn, os.path.abspath(a.work), pattern, h, t, a.snr, a.step, eng, a.keep) for h in a.alts for t in a.tilts]
    done = []
    for jb in todo:                                                   # reuse finished runs
        rp = os.path.join(jb[1], f"H{jb[3]:g}_T{jb[4]:g}", "result.json")
        if os.path.exists(rp): done.append(json.load(open(rp)))
    todo = [jb for jb in todo if not os.path.exists(os.path.join(jb[1], f"H{jb[3]:g}_T{jb[4]:g}", "result.json"))]
    print(f"{len(done)} runs reused, {len(todo)} to run", flush=True)
    with Pool(a.jobs) as pool:
        done += pool.map(job, todo, chunksize=1)
    df = pd.DataFrame(done).sort_values(["alt_m", "tilt_deg"])
    df.to_csv(a.out, index=False, float_format="%.3f"); print("wrote", a.out)


if __name__ == "__main__":
    main()
