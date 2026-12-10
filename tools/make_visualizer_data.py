#!/usr/bin/env python3
"""Data files for the echo_twin radar visualizer (three JSON files, {rows, meta}).

frames.json : every 0.1 s (a pulse starts at each): UAV state, per-link truth from the engine logs, expected
              SNR after processing, and 200 received I/Q samples (50 us from the pulse start) at LW1 and LW2,
              as base64 little-endian int16 pairs (I, Q) times iq_scale_* [sqrt(W)].
rdmaps.json : every 0.5 s: range-Doppler maps of the 128-pulse CPI that starts there. Matched filter with 4x
              range interpolation (filter taps Hamming-weighted, as in range-sidelobe control), no window over pulses,
              512-point Doppler FFT cropped to +/-1 kHz. Values
              are dB above the map's noise level (median/ln2), coded as uint8 = round((dB + 10) * 4), stored
              base64 with range as the fast index. LW2 is given with and without the zero-Doppler canceller.
cpi.json    : the same 128-pulse blocks before the Doppler FFT: received |x|^2 for the first 80 samples of each
              pulse interval (fast time) x 128 pulses (slow time), the same after the matched filter (range bins), and
              the complex slow-time samples in the echo's range bin, in units of the noise rms (float32 I, Q).
flight.json : for each frame, the block that contains it: range-time and Doppler-time rows (max over the other
              axis, uint8 like the maps), the measured echo (parabolic peak) and its error against the logged truth,
              only where the expected SNR is >= 18 dB, the Doppler is steady and, at LW2, outside the canceller notch.
block_iq.json: the complete received I/Q (128 pulses x 400 samples, int16 pairs x scale, sqrt(W)) of the block that
              contains each --extra_t time, at both towers.
setup.json  : one row: towers, antenna boresights and tilts, waveform and processing constants, the transmitted chirp.

  python3 tools/make_visualizer_data.py --run out --config scenario/global.json --dst <folder>
"""
import argparse, base64, json, math, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from make_scenario import latlon_of  # noqa: E402

C = 299792458.0
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="out"); ap.add_argument("--config", default="scenario/global.json")
ap.add_argument("--dst", required=True); ap.add_argument("--frame_dt", type=float, default=0.02)
ap.add_argument("--rd_dt", type=float, default=0.5)
ap.add_argument("--extra_t", type=float, nargs="*", default=[27.3], help="also store the blocks containing these times")
a = ap.parse_args()
code = open(os.path.abspath(__file__)).read()
cfg_dir = os.path.dirname(a.config); g = json.load(open(a.config))
o = (g["origin"]["lat_deg"], g["origin"]["lon_deg"]); ground = g["origin"]["alt_m"]
nodes = {n: json.load(open(os.path.join(cfg_dir, "nodes", f"{n}.json"))) for n in ("LW1", "LW2")}
tx = nodes["LW1"]["tx"]; fs = tx["sample_rate_hz"]; fc = tx["frequency_hz"]; pt = tx["power_dbm"]
nf = nodes["LW2"]["rx"].get("noise_figure_db", 5); noise = -174 + nf + 10 * math.log10(fs)

def sigmf(base):
    return np.memmap(base + ".sigmf-data", dtype=np.complex64, mode="r")
wf = np.asarray(sigmf(os.path.normpath(os.path.join(cfg_dir, "nodes", tx["iq_file"]))), dtype=np.complex128)
on = np.abs(wf[:400000]) > 0; npri = int(np.nonzero(on[1:] & ~on[:-1])[0][0] + 1)
idx = np.nonzero(on[:npri])[0]; pulse = wf[idx[0]:idx[-1] + 1]; pri = npri / fs
cpi, up, ndop = 128, 4, 512; win = np.ones(cpi)                       # no window across pulses
ref = pulse * np.hamming(len(pulse))                                  # matched-filter taps, Hamming-weighted (range sidelobes)
g_proc = 10 * math.log10(abs(np.sum(pulse * np.conj(ref))) ** 2 / np.sum(np.abs(ref) ** 2) * win.sum() ** 2 / (win ** 2).sum())
rx = {"LW1": sigmf(os.path.join(a.run, "LW1_rx")), "LW2": sigmf(os.path.join(a.run, "LW2_rx"))}
n_tot = min(len(v) for v in rx.values()); T = n_tot / fs

# ---- truth from the engine logs, at the frame instants (logs are every 0.25 ms)
step = 0.00025; key = lambda t: np.round(np.asarray(t) / step).astype(np.int64)
n_iq = 200
frame_t = np.round(np.arange(0, T - n_iq / fs - 1e-9, a.frame_dt), 6)
want = set(key(frame_t).tolist())
def load(path, cols):
    out = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=2_000_000):
        out.append(ch[np.isin(key(ch.time_s), list(want))])
    d = pd.concat(out); d["k"] = key(d.time_s); return d
pl = load(os.path.join(a.run, "path_loss.csv"), ["time_s", "link", "kind", "distance_m", "path_loss_db", "rx_power_dbm",
                                                  "tx_gain_dbi", "rx_gain_dbi"])
pdp = load(os.path.join(a.run, "phase_doppler.csv"), ["time_s", "link", "kind", "distance_m", "phase_deg", "doppler_hz"])
tr = load(os.path.join(a.run, "trajectories.csv"), ["time_s", "node", "x_east_m", "y_north_m", "z_up_m", "vx", "vy"])
mono, bi, direct = "LW1->drone->LW1", "LW1->drone->LW2", "LW1->LW2"
def col(df, link, kind, c):
    s = df[(df.link == link) & (df.kind == kind)].drop_duplicates("k").set_index("k")[c]
    return s.reindex(key(frame_t)).to_numpy()
u = tr[tr.node == "drone"].drop_duplicates("k").set_index("k").reindex(key(frame_t))
towers = tr[tr.node.isin(["LW1", "LW2"])].drop_duplicates("node").set_index("node")
L = float(np.linalg.norm(towers.loc["LW2", ["x_east_m", "y_north_m", "z_up_m"]].to_numpy(float)
                         - towers.loc["LW1", ["x_east_m", "y_north_m", "z_up_m"]].to_numpy(float)))

def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()
def iq_b64(x):
    x = np.asarray(x, np.complex128); s = max(np.max(np.abs(np.r_[x.real, x.imag])), 1e-30) / 32000.0
    q = np.empty(2 * len(x), "<i2"); q[0::2] = np.round(x.real / s); q[1::2] = np.round(x.imag / s)
    return b64(q), float(f"{s:.6e}")

p_mono = col(pl, mono, "echo_total", "rx_power_dbm"); p_bi = col(pl, bi, "echo_total", "rx_power_dbm")

# signal chain of each echo path, for the I/Q-plane view: transmitted -> arriving at the UAV (as a 0 dBi antenna
# would receive it) -> re-radiated (x sqrt(4 pi sigma / lambda^2), no phase) -> received at the radar
sig4 = lambda v: float(f"{v:.4e}")
def iq_of(dbm, deg):
    amp = math.sqrt(10 ** ((dbm - 30) / 10)); return sig4(amp * math.cos(math.radians(deg))), sig4(amp * math.sin(math.radians(deg)))
wrap = lambda d: (d + 180.0) % 360.0 - 180.0
chain = {}
for pre, link in (("m", mono), ("b", bi)):
    gt = col(pl, link, "hop_tx_target", "tx_gain_dbi"); pl1 = col(pl, link, "hop_tx_target", "path_loss_db")
    pl2 = col(pl, link, "hop_target_rx", "path_loss_db"); gr = col(pl, link, "hop_target_rx", "rx_gain_dbi")
    plnet = col(pl, link, "echo_total", "path_loss_db"); prx = col(pl, link, "echo_total", "rx_power_dbm")
    ph1 = col(pdp, link, "hop_tx_target", "phase_deg"); ph2 = col(pdp, link, "hop_target_rx", "phase_deg")
    phrx = col(pdp, link, "echo_total", "phase_deg")
    r1 = col(pdp, link, "hop_tx_target", "distance_m"); r2 = col(pdp, link, "hop_target_rx", "distance_m")
    chain[pre] = dict(gt=gt, pl1=pl1, pl2=pl2, gr=gr, gsig=pl1 + pl2 - plnet, prx=prx, ph1=ph1, ph2=ph2, phrx=phrx, r1=r1, r2=r2)
    resid = np.max(np.abs((pt + gt - pl1 + (pl1 + pl2 - plnet) - pl2 + gr) - prx))
    presid = np.max(np.abs(wrap(ph1 + ph2 - phrx)))
    print(f"chain {pre}: power closes to {resid:.2e} dB, phase to {presid:.2e} deg")
def chain_fields(i):
    out = {}
    for pre, c in chain.items():
        inc = pt + c["gt"][i] - c["pl1"][i]; rr = inc + c["gsig"][i]
        stages = (("inc", inc, c["ph1"][i]), ("rr", rr, c["ph1"][i]), ("rx", c["prx"][i], c["phrx"][i]))
        out.update({f"{pre}_r1": round(float(c["r1"][i]), 2), f"{pre}_r2": round(float(c["r2"][i]), 2),
                    f"{pre}_gt": round(float(c["gt"][i]), 2), f"{pre}_pl1": round(float(c["pl1"][i]), 2),
                    f"{pre}_ph1": round(float(c["ph1"][i]), 2), f"{pre}_gsig": round(float(c["gsig"][i]), 2),
                    f"{pre}_pl2": round(float(c["pl2"][i]), 2), f"{pre}_gr": round(float(c["gr"][i]), 2),
                    f"{pre}_ph2": round(float(c["ph2"][i]), 2)})
        for st_, dbm, deg in stages:
            iv, qv = iq_of(dbm, deg)
            out.update({f"{pre}_{st_}_dbm": round(float(dbm), 2), f"{pre}_{st_}_deg": round(float(deg), 2),
                        f"{pre}_{st_}_i": iv, f"{pre}_{st_}_q": qv})
    return out
p_dir = col(pl, direct, "direct", "rx_power_dbm")
rows = []
for i, t in enumerate(frame_t):
    n0 = int(round(t * fs)); r = u.iloc[i]
    lat, lon = latlon_of(r.x_east_m, r.y_north_m, o)
    iq1, s1 = iq_b64(rx["LW1"][n0:n0 + n_iq]); iq2, s2 = iq_b64(rx["LW2"][n0:n0 + n_iq])
    rows.append(dict(
        t=round(float(t), 3), x=round(float(r.x_east_m), 2), y=round(float(r.y_north_m), 2),
        alt=round(float(r.z_up_m), 2), lat=round(lat, 6), lon=round(lon, 6),
        speed=round(float(math.hypot(r.vx, r.vy)), 1), heading=round(math.degrees(math.atan2(r.vx, r.vy)) % 360, 1),
        r1=round(float(col(pdp, bi, "hop_tx_target", "distance_m")[i]), 2),
        r2=round(float(col(pdp, bi, "hop_target_rx", "distance_m")[i]), 2),
        path_mono=round(float(col(pdp, mono, "echo_total", "distance_m")[i]), 2),
        path_bi=round(float(col(pdp, bi, "echo_total", "distance_m")[i]), 2),
        dop_mono=round(float(col(pdp, mono, "echo_total", "doppler_hz")[i]), 2),
        dop_bi=round(float(col(pdp, bi, "echo_total", "doppler_hz")[i]), 2),
        p_mono=round(float(p_mono[i]), 2), p_bi=round(float(p_bi[i]), 2), p_direct=round(float(p_dir[i]), 2),
        snr_mono=round(float(p_mono[i] - noise + g_proc), 1), snr_bi=round(float(p_bi[i] - noise + g_proc), 1),
        iq_lw1=iq1, iq_scale_lw1=s1, iq_lw2=iq2, iq_scale_lw2=s2, **chain_fields(i)))
print(f"frames: {len(rows)} rows, {frame_t[0]}..{frame_t[-1]} s")

# ---- range-Doppler maps
nfft = 1 << int(np.ceil(np.log2(npri + len(pulse)))); H = np.conj(np.fft.fft(ref, nfft))
fd = np.fft.fftshift(np.fft.fftfreq(ndop, d=pri)); keep = np.abs(fd) <= 1000.0 + 1e-9
ranges = {"LW1": 1000.0, "LW2": 1500.0}                              # max range / bistatic path shown [m]
nbins = {k: int(math.floor(v / ({"LW1": C / 2, "LW2": C}[k] / fs / up))) + 1 for k, v in ranges.items()}
def rdmap(x, nb, cancel):
    X = np.asarray(x, np.complex128).reshape(cpi, npri)
    P = np.fft.fft(X, nfft, axis=1) * H; h = nfft // 2
    Pz = np.concatenate([P[:, :h], np.zeros((cpi, nfft * (up - 1)), complex), P[:, h:]], axis=1)
    mf = np.fft.ifft(Pz, axis=1)[:, :nb] * up
    if cancel:
        mf = mf - mf.mean(axis=0, keepdims=True)
    rd = np.fft.fftshift(np.fft.fft(mf * win[:, None], ndop, axis=0), axes=0)[keep]
    p = np.abs(rd) ** 2; db = 10 * np.log10(p / (np.median(p) / math.log(2)) + 1e-30)
    return np.clip(np.round((db + 10) * 4), 0, 255).astype(np.uint8)   # [doppler, range], range fastest
tblk = cpi * pri                                                      # 12.8 ms, blocks back to back from t = 0
blk_k = sorted({int(math.floor(t / tblk + 1e-9)) for t in list(np.arange(0, T - tblk - 1e-9, a.rd_dt)) + list(a.extra_t)})
blk_k = [k for k in blk_k if (k + 1) * cpi * npri <= n_tot]
rd_rows = []
for kb in blk_k:
    n0 = kb * cpi * npri; t = round(n0 / fs, 4); seg = {k: rx[k][n0:n0 + cpi * npri] for k in rx}
    rd_rows.append(dict(t=t, rd_lw1=b64(rdmap(seg["LW1"], nbins["LW1"], False)),
                        rd_lw2=b64(rdmap(seg["LW2"], nbins["LW2"], True)), rd_lw2_raw=b64(rdmap(seg["LW2"], nbins["LW2"], False))))
print(f"rdmaps: {len(rd_rows)} rows, {nbins} range bins, {int(keep.sum())} Doppler bins")

# ---- fast-time x slow-time matrices of the same CPIs (the data cube before the Doppler FFT)
n_ft = 80                                                             # first 20 us of each pulse interval
def q8(p):                                                            # power -> dB above the matrix noise -> uint8
    db = 10 * np.log10(p / (np.median(p) / math.log(2)) + 1e-30)
    return np.clip(np.round((db + 10) * 4), 0, 255).astype(np.uint8)
def mf_matrix(x, nb):
    X = np.asarray(x, np.complex128).reshape(cpi, npri)
    P = np.fft.fft(X, nfft, axis=1) * H; h = nfft // 2
    Pz = np.concatenate([P[:, :h], np.zeros((cpi, nfft * (up - 1)), complex), P[:, h:]], axis=1)
    return np.fft.ifft(Pz, axis=1)[:, :nb] * up, X
frame_at = lambda t: rows[int(np.argmin(np.abs(frame_t - (t + tblk / 2))))]   # frame nearest the block centre
cpi_rows = []
for t in [r["t"] for r in rd_rows]:
    n0 = int(round(t * fs)); out = {"t": t}
    for k, key, path in (("LW1", "lw1", "path_mono"), ("LW2", "lw2", "path_bi")):
        mf, X = mf_matrix(rx[k][n0:n0 + cpi * npri], nbins[k])
        out[f"ft_{key}"] = b64(q8(np.abs(X[:, :n_ft]) ** 2))         # raw samples, |x|^2, [pulse, fast-time sample]
        out[f"mf_{key}"] = b64(q8(np.abs(mf) ** 2))                   # after matched filter, [pulse, range bin]
        step_m = (C / 2 if k == "LW1" else C) / fs / up
        truth = frame_at(t)[path] / (2 if k == "LW1" else 1)
        kb = int(min(nbins[k] - 1, max(0, round(truth / step_m))))
        sig = mf[:, kb] / math.sqrt(np.median(np.abs(mf) ** 2) / math.log(2))   # slow time, in units of the noise rms
        out[f"st_{key}"] = b64(np.column_stack([sig.real, sig.imag]).astype("<f4"))
        out[f"st_bin_{key}_m"] = round(kb * step_m, 1)
    cpi_rows.append(out)
print(f"cpi: {len(cpi_rows)} rows, {n_ft} fast-time samples, {cpi} pulses")

# ---- full complex I/Q of the blocks that contain the --extra_t times (for per-pulse and per-bin FFTs in the page)
biq_rows = []
for te in a.extra_t:
    kb = int(math.floor(te / tblk + 1e-9)); n0 = kb * cpi * npri; out = {"t": round(n0 / fs, 4), "for_t": te,
                                                                         "pulse_at_t": int(round((te - n0 / fs) / pri))}
    for k in ("LW1", "LW2"):
        b, sc = iq_b64(np.asarray(rx[k][n0:n0 + cpi * npri], np.complex128)); out[f"iq_{k.lower()}"] = b; out[f"iq_scale_{k.lower()}"] = sc
    biq_rows.append(out)
print(f"block_iq: {len(biq_rows)} block(s), {cpi} x {npri} samples per tower")

# ---- over the flight: for each frame, the block that contains it -> range-time / Doppler-time rows and the
# measured echo (parabolic peak of the range-Doppler map) against the logged truth
def rd_db(x, nb, cancel):
    X = np.asarray(x, np.complex128).reshape(cpi, npri)
    P = np.fft.fft(X, nfft, axis=1) * H; h = nfft // 2
    Pz = np.concatenate([P[:, :h], np.zeros((cpi, nfft * (up - 1)), complex), P[:, h:]], axis=1)
    mfm = np.fft.ifft(Pz, axis=1)[:, :nb] * up
    if cancel:
        mfm = mfm - mfm.mean(axis=0, keepdims=True)
    p = np.abs(np.fft.fftshift(np.fft.fft(mfm * win[:, None], ndop, axis=0), axes=0)[keep]) ** 2
    return 10 * np.log10(p / (np.median(p) / math.log(2)) + 1e-30)
def para(a0, b0, c0):
    d = a0 - 2 * b0 + c0
    return 0.0 if d == 0 else 0.5 * (a0 - c0) / d
fdk = fd[keep]; flight_rows = []; kf = max(1, int(round(0.1 / a.frame_dt)))   # one block per 0.1 s
for i, t in enumerate(frame_t):
    if i % kf:
        continue
    kb = int(math.floor(t / tblk + 1e-9)); n0 = kb * cpi * npri
    if n0 + cpi * npri > n_tot:
        continue
    fr = frame_at(n0 / fs); row = {"t": round(float(t), 1), "block_t": round(n0 / fs, 4)}
    for k, key, path, dop, cancel in (("LW1", "lw1", "path_mono", "dop_mono", False), ("LW2", "lw2", "path_bi", "dop_bi", True)):
        M = rd_db(rx[k][n0:n0 + cpi * npri], nbins[k], cancel)
        rti, dti = M.max(axis=0), M.max(axis=1)
        q8b = lambda v: np.clip(np.round((v + 10) * 4), 0, 255).astype(np.uint8)
        d_, r_ = np.unravel_index(int(np.argmax(M)), M.shape)
        rr = r_ + (para(M[d_, r_ - 1], M[d_, r_], M[d_, r_ + 1]) if 0 < r_ < M.shape[1] - 1 else 0)
        dd = d_ + (para(M[d_ - 1, r_], M[d_, r_], M[d_ + 1, r_]) if 0 < d_ < M.shape[0] - 1 else 0)
        step_m = (C / 2 if k == "LW1" else C) / fs / up
        meas_r, meas_f = rr * step_m, fdk[0] + dd * (fdk[1] - fdk[0])
        tru_r, tru_f = fr[path] / (2 if k == "LW1" else 1), fr[dop]
        snr_exp = fr["snr_mono" if k == "LW1" else "snr_bi"]
        prev, nxt = rows[max(0, i - kf)][dop], rows[min(len(rows) - 1, i + kf)][dop]
        valid = (snr_exp >= 18.0) and abs(nxt - prev) < 20.0 and (k == "LW1" or abs(tru_f) > 2 / tblk)
        row.update({f"rti_{key}": b64(q8b(rti)), f"dti_{key}": b64(q8b(dti)), f"meas_r_{key}": round(float(meas_r), 2),
                    f"meas_f_{key}": round(float(meas_f), 2), f"peak_db_{key}": round(float(M[d_, r_]), 2),
                    f"err_r_{key}": round(float(meas_r - tru_r), 2) if valid else None,
                    f"err_f_{key}": round(float(meas_f - tru_f), 2) if valid else None})
        # detection: strongest cell >= 13 dB above noise, within one resolution cell of the logged echo (c/B of path, 78 Hz)
        # at the block centre; LW2 with the zero-Doppler canceller on (removes the direct path, and any echo inside its notch)
        Md = M
        d2, r2 = np.unravel_index(int(np.argmax(Md)), Md.shape)
        rr2 = r2 + (para(Md[d2, r2 - 1], Md[d2, r2], Md[d2, r2 + 1]) if 0 < r2 < Md.shape[1] - 1 else 0)
        dd2 = d2 + (para(Md[d2 - 1, r2], Md[d2, r2], Md[d2 + 1, r2]) if 0 < d2 < Md.shape[0] - 1 else 0)
        fc = fr                                              # frame_at already picks the block centre
        tol = C / 3.2e6 / (2 if k == "LW1" else 1)
        det = (Md[d2, r2] >= 13.0 and abs(rr2 * step_m - fc[path] / (2 if k == "LW1" else 1)) <= tol
               and abs(fdk[0] + dd2 * (fdk[1] - fdk[0]) - fc[dop]) <= 78.0)
        row[f"det_{key}"] = int(det)
        if cancel:                                           # LW2 also without the canceller: the echo must then beat the direct path
            Mn = rd_db(rx[k][n0:n0 + cpi * npri], nbins[k], False)
            d3_, r3 = np.unravel_index(int(np.argmax(Mn)), Mn.shape)
            rr3 = r3 + (para(Mn[d3_, r3 - 1], Mn[d3_, r3], Mn[d3_, r3 + 1]) if 0 < r3 < Mn.shape[1] - 1 else 0)
            dd3 = d3_ + (para(Mn[d3_ - 1, r3], Mn[d3_, r3], Mn[d3_ + 1, r3]) if 0 < d3_ < Mn.shape[0] - 1 else 0)
            row[f"det_{key}_nc"] = int(Mn[d3_, r3] >= 13.0 and abs(rr3 * step_m - fc[path]) <= tol
                                       and abs(fdk[0] + dd3 * (fdk[1] - fdk[0]) - fc[dop]) <= 78.0 and fc["b_rx_dbm"] > fc["p_direct"])
    flight_rows.append(row)
for key in ("lw1", "lw2"):
    er = np.array([r[f"err_r_{key}"] for r in flight_rows if r[f"err_r_{key}"] is not None])
    ef = np.array([r[f"err_f_{key}"] for r in flight_rows if r[f"err_f_{key}"] is not None])
    print(f"flight {key}: {len(er)} valid blocks, range error {er.mean():+.2f} +/- {er.std():.2f} m, Doppler {ef.mean():+.2f} +/- {ef.std():.2f} Hz")

def tower(n):
    r = towers.loc[n]; lat, lon = latlon_of(r.x_east_m, r.y_north_m, o); ant = nodes[n]["rx"]
    return {f"{n.lower()}_x": round(float(r.x_east_m), 2), f"{n.lower()}_y": round(float(r.y_north_m), 2),
            f"{n.lower()}_z": round(float(r.z_up_m), 2), f"{n.lower()}_lat": round(lat, 6), f"{n.lower()}_lon": round(lon, 6),
            f"{n.lower()}_boresight": ant.get("antenna_bearing_deg"), f"{n.lower()}_tilt": ant.get("antenna_tilt_deg", 0.0)}
def pattern_fields():                                                  # tower antenna gain table (uint8, 0.25 dB codes)
    pf = nodes["LW1"]["rx"].get("antenna_pattern_file")
    if not pf:
        return {}
    t = np.loadtxt(os.path.normpath(os.path.join(cfg_dir, "nodes", pf)), delimiter=",", comments="#")
    az, el = np.unique(t[:, 0]), np.unique(t[:, 1]); g = t[:, 2].reshape(len(el), len(az))   # [el][az]
    pk = g.max(); ia0, ie0 = int(np.argmin(np.abs(az))), int(np.argmin(np.abs(el)))
    cut_az, cut_el = g[ie0, ia0:], g[ie0:, ia0]                            # from boresight outwards
    hp_az = 2 * float(az[ia0 + int(np.argmax(cut_az < pk - 3))]); hp_el = 2 * float(el[ie0 + int(np.argmax(cut_el < pk - 3))])
    import re
    m = re.search(r"#\s*(\d+)-element", open(os.path.normpath(os.path.join(cfg_dir, "nodes", pf))).read(400))
    k = max(1, int(round(1.0 / (az[1] - az[0]))))                       # page heat map: about 1 degree is plenty
    az, el, g = az[::k], el[::k], g[::k, ::k]
    return dict(hpbw_az_deg=round(hp_az, 2), hpbw_el_deg=round(hp_el, 2), antenna_elements=int(m.group(1)) if m else None,
                pattern_b64=b64(np.clip(np.round((g + 40) * 4), 0, 255).astype(np.uint8)), pattern_naz=len(az), pattern_nel=len(el),
                pattern_az0=float(az[0]), pattern_daz=float(az[1] - az[0]), pattern_el0=float(el[0]), pattern_del=float(el[1] - el[0]),
                pattern_db_offset=-40.0, pattern_db_per_code=0.25, pattern_peak_dbi=round(float(g.max()), 2))
setup = dict(**tower("LW1"), **tower("LW2"), baseline_m=round(L, 1), fc_hz=fc, fs_hz=fs, bandwidth_hz=3.2e6,
             pulse_us=len(pulse) / fs * 1e6, pri_us=pri * 1e6, cpi_pulses=cpi, pt_dbm=pt, noise_dbm=round(noise, 1),
             gproc_db=round(g_proc, 1), snr_threshold_db=13.0, rcs_m2=0.073,
             frame_dt_s=a.frame_dt, **pattern_fields(), rd_dt_s=a.rd_dt, iq_samples=n_iq,
             rd_bins_lw1=nbins["LW1"], rd_step_lw1_m=round(C / 2 / fs / up, 4),
             rd_bins_lw2=nbins["LW2"], rd_step_lw2_m=round(C / fs / up, 4),
             rd_doppler_bins=int(keep.sum()), rd_doppler_first_hz=round(float(fd[keep][0]), 4),
             rd_doppler_step_hz=round(float(fd[1] - fd[0]), 4), rd_db_offset=-10.0, rd_db_per_code=0.25,
             chirp_b64=b64(np.column_stack([pulse.real, pulse.imag]).astype("<f4")), chirp_len=len(pulse),
             mf_taps_b64=b64(np.column_stack([ref.real, ref.imag]).astype("<f4")), range_window="hamming", doppler_window="none",
             range_lpg_db=round(10 * math.log10(abs(np.sum(pulse * np.conj(ref))) ** 2 / (np.sum(np.abs(pulse) ** 2) * np.sum(np.abs(ref) ** 2))), 2),
             iq_unit="sqrt(W)", origin_lat=o[0], origin_lon=o[1], tx_dbm=round(pt, 2), tx_phase_deg=0.0,
             tx_i_sqrtw=sig4(math.sqrt(10 ** ((pt - 30) / 10))), tx_q_sqrtw=0.0, ft_samples=n_ft, block_s=tblk,
             direct_phase_deg=round(float(pdp[(pdp.link == direct) & (pdp.kind == "direct")].phase_deg.iloc[0]), 3))
meta = [{"label": "make_visualizer_data.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "echo_twin run: LW1_rx and LW2_rx SigMF recordings (4 MS/s), path_loss.csv, "
                                     "phase_doppler.csv, trajectories.csv; scenario/global.json and node files"}]
os.makedirs(a.dst, exist_ok=True)
for name, rr in (("frames", rows), ("rdmaps", rd_rows), ("cpi", cpi_rows), ("flight", flight_rows), ("block_iq", biq_rows), ("setup", [setup])):
    p = os.path.join(a.dst, f"{name}.json"); json.dump({"rows": rr, "meta": meta}, open(p, "w"), separators=(",", ":"))
    print(f"wrote {p}: {os.path.getsize(p) / 1e6:.2f} MB")
