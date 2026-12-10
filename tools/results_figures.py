#!/usr/bin/env python3
"""Result figures for one instant of an echo_twin run (default t = 27.3 s), computed from the received SigMF
I/Q and the engine logs: scenario, signal chain on the I/Q plane, one-pulse matched filter (range bins and
4x interpolation points), fast-time x slow-time block, Doppler FFT of the echo bin, range-Doppler maps.
  python3 tools/results_figures.py --run out --data <visualizer data folder> --t 27.3 --out out/results"""
import argparse, base64, json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Wedge, Circle
import numpy as np

C = 299792458.0
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="out"); ap.add_argument("--data", required=True)
ap.add_argument("--t", type=float, default=27.3); ap.add_argument("--out", default="out/results"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
L = lambda n: json.load(open(f"{a.data}/{n}.json"))["rows"]
su = L("setup")[0]; frames = L("frames"); F = min(frames, key=lambda r: abs(r["t"] - a.t))
fs, npri, cpi, up = su["fs_hz"], int(round(su["pri_us"] * 1e-6 * su["fs_hz"])), int(su["cpi_pulses"]), 4
pri = npri / fs; lam = C / su["fc_hz"]
ch = (lambda v: v[0::2] + 1j * v[1::2])(np.frombuffer(base64.b64decode(su["chirp_b64"]), "<f4").astype(float))
rx = {k: np.memmap(f"{a.run}/{k}_rx.sigmf-data", dtype=np.complex64, mode="r") for k in ("LW1", "LW2")}
sig2 = 10 ** ((su["noise_dbm"] - 30) / 10)                         # noise power per sample [W]
nfft = 512; H = np.conj(np.fft.fft(ch, nfft)); win = np.hanning(cpi); ndop = 512
dirline = open(f"{a.run}/phase_doppler.csv").read().split("\n")[1].split(",")
ph_direct = float(dirline[7])                                      # static direct path phase [deg]

# palette (validated reference instance, light mode) and a one-hue sequential ramp
BLUE, ORANGE, AQUA, VIOLET, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 11, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 100})
def save(fig, name):
    p = f"{a.out}/{name}.png"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", p)

def mf(X):                                                         # rows of 400 samples -> 4x interpolated MF output
    P = np.fft.fft(X, nfft, axis=-1) * H; h = nfft // 2
    Pz = np.concatenate([P[..., :h], np.zeros(P.shape[:-1] + (nfft * (up - 1),), complex), P[..., h:]], axis=-1)
    return np.fft.ifft(Pz, axis=-1) * up
def delayed(tau_s, n=npri):                                        # ideal band-limited delay of the chirp
    x = np.zeros(4096, complex); x[:len(ch)] = ch; f = np.fft.fftfreq(4096, 1 / fs)
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * tau_s))[:n]
amp = lambda dbm, deg: math.sqrt(10 ** ((dbm - 30) / 10)) * np.exp(1j * math.radians(deg))
mf_noise = sig2 * np.sum(np.abs(ch) ** 2)                          # noise power at the MF output
rd_noise = mf_noise * np.sum(win ** 2)                             # ... after the windowed Doppler FFT
db = lambda p, n: 10 * np.log10(np.maximum(p, 1e-30) / n)
T = F["t"]; tau = {"LW1": F["path_mono"] / C, "LW2": F["path_bi"] / C}; tau_d = su["baseline_m"] / C
unit = {"LW1": C / 2 / fs / up, "LW2": C / fs / up}; xmax = {"LW1": 1000, "LW2": 1500}
xlab = {"LW1": "Range (m)", "LW2": "Bistatic path R₁ + R₂ (m)"}
truth_x = {"LW1": F["path_mono"] / 2, "LW2": F["path_bi"]}; truth_f = {"LW1": F["dop_mono"], "LW2": F["dop_bi"]}
col = {"LW1": BLUE, "LW2": ORANGE}

# ---------------- 1. scenario
tr = [r for r in frames]; xs = np.array([r["x"] for r in tr]); ys = np.array([r["y"] for r in tr]); ts = np.array([r["t"] for r in tr])
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.22})
A = ax[0]; A.set_aspect("equal")
for k, bo in (("lw1", su["lw1_boresight"]), ("lw2", su["lw2_boresight"])):
    c = BLUE if k == "lw1" else ORANGE; px, py = su[f"{k}_x"], su[f"{k}_y"]
    A.add_patch(Wedge((px, py), 1400, 90 - bo - su["hpbw_az_deg"] / 2, 90 - bo + su["hpbw_az_deg"] / 2, color=c, alpha=0.10, lw=0))
    A.plot([px, px + 700 * math.sin(math.radians(bo))], [py, py + 700 * math.cos(math.radians(bo))], color=c, lw=1, alpha=0.7)
A.plot([su["lw1_x"], su["lw2_x"]], [su["lw1_y"], su["lw2_y"]], ls="--", color=MUTED, lw=1)
A.text(su["lw2_x"] + 40, su["lw2_y"] - 150, f"baseline {su['baseline_m']:.1f} m:\nelevation nulls face each other", ha="center", fontsize=8.5, color=MUTED)
A.plot(xs, ys, color="#bdbdbd", lw=2.2); i = int(np.argmin(np.abs(ts - T))); A.plot(xs[:i + 1], ys[:i + 1], color=INK, lw=2.2)
for k, nm, mk in (("lw1", "LW1 (Tx + Rx)", "^"), ("lw2", "LW2 (Rx)", "s")):
    c = BLUE if k == "lw1" else ORANGE
    A.plot(su[f"{k}_x"], su[f"{k}_y"], mk, ms=11, color=c, mec="white", mew=1.5, zorder=5)
    A.annotate(nm, (su[f"{k}_x"], su[f"{k}_y"]), xytext=(0, -20), textcoords="offset points", ha="center", fontsize=9)
    A.plot([su[f"{k}_x"], F["x"]], [su[f"{k}_y"], F["y"]], ls=":", color=c, lw=1.2)
A.plot(F["x"], F["y"], "o", ms=10, color=INK, mec="white", mew=2, zorder=6)
A.annotate(f"UAV at t = {T:g} s\n{F['alt']:.0f} m AGL, {F['speed']:.0f} m/s, heading {F['heading']:.0f}°", (F["x"], F["y"]),
           xytext=(12, 6), textcoords="offset points", fontsize=9)
A.annotate(f"R₁ = {F['r1']:.1f} m", ((su["lw1_x"] + F["x"]) / 2, (su["lw1_y"] + F["y"]) / 2), xytext=(-24, -12), textcoords="offset points",
           color=INK, fontsize=9, ha="center", va="top")
A.annotate(f"R₂ = {F['r2']:.1f} m", ((su["lw2_x"] + F["x"]) / 2, (su["lw2_y"] + F["y"]) / 2), xytext=(0, 12), textcoords="offset points",
           color=INK, fontsize=9, ha="center", va="bottom")
A.set_xlim(-620, 260); A.set_ylim(-120, 560); A.set_xlabel("East of take-off point (m)"); A.set_ylabel("North (m)")
A.set_title(f"Geometry: Yagis facing each other, tilted up {su.get('lw1_tilt', 0):g}°; UAV route (black = flown)", loc="left")
B = ax[1]; thr = su["snr_threshold_db"]
B.plot(ts, [r["snr_mono"] for r in tr], color=BLUE, lw=2, label="LW1, monostatic"); B.plot(ts, [r["snr_bi"] for r in tr], color=ORANGE, lw=2, label="LW2, bistatic")
B.axhline(thr, color=MUTED, ls="--", lw=1); B.text(ts[-1], thr + 1, f"detection threshold {thr:g} dB", ha="right", fontsize=8.5, color=MUTED)
B.axvline(T, color=INK, lw=1); B.plot([T, T], [F["snr_mono"], F["snr_bi"]], "o", color=INK, ms=5)
B.annotate(f"{F['snr_mono']:.1f} dB", (T, F["snr_mono"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
B.annotate(f"{F['snr_bi']:.1f} dB", (T, F["snr_bi"]), xytext=(6, -12), textcoords="offset points", fontsize=9)
B.set_ylim(-20, 60); B.set_xlabel("Time (s)"); B.set_ylabel("Expected echo SNR after processing (dB)"); B.legend(loc="upper right")
B.set_title("Echo SNR over the flight (matched filter + 128-pulse Doppler)", loc="left")
save(fig, "fig1_scenario")

# ---------------- 2. signal chain on the I/Q plane
fig, ax = plt.subplots(2, 4, figsize=(15, 10.2), gridspec_kw={"hspace": 0.95, "wspace": 0.35})
for row, (pre, rxn) in enumerate((("b", "LW2"), ("m", "LW1"))):
    stages = [("1. Transmitted by LW1", su["tx_dbm"], 0.0, "transmitter output (reference)"),
              ("2. Arriving at the UAV", F[f"{pre}_inc_dbm"], F[f"{pre}_inc_deg"], f"+{F[f'{pre}_gt']:.2f} dBi, −{F[f'{pre}_pl1']:.2f} dB over {F[f'{pre}_r1']:.1f} m"),
              ("3. Re-radiated by the UAV", F[f"{pre}_rr_dbm"], F[f"{pre}_rr_deg"], f"+{F[f'{pre}_gsig']:.2f} dB (σ = 0.073 m²), no phase"),
              (f"4. Echo received at {rxn}", F[f"{pre}_rx_dbm"], F[f"{pre}_rx_deg"], f"−{F[f'{pre}_pl2']:.2f} dB over {F[f'{pre}_r2']:.1f} m, {F[f'{pre}_gr']:+.2f} dBi")]
    for j, (ttl, dbm, deg, note) in enumerate(stages):
        A = ax[row, j]; z = complex(su["tx_i_sqrtw"], su["tx_q_sqrtw"]) if j == 0 else amp(dbm, deg); ex = math.floor(math.log10(abs(z))); s = 10.0 ** -ex; lim = math.ceil(abs(z) * s * 1.3 * 2) / 2
        c = INK if j == 0 else (AQUA if j < 3 else col[rxn])
        dots = z * ch * s
        A.plot(dots.real, dots.imag, "o", ms=3.5, color=c, alpha=0.25, mec="none")
        A.add_patch(Circle((0, 0), abs(z) * s, fill=False, ls=":", color=c, lw=1, alpha=0.6))
        A.annotate("", (z.real * s, z.imag * s), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=14))
        A.axhline(0, color="#9e9e9e", lw=0.8); A.axvline(0, color="#9e9e9e", lw=0.8)
        A.set_xlim(-lim, lim); A.set_ylim(-lim, lim); A.set_aspect("equal")
        A.set_xlabel(f"I (×10^{ex} √W)" if ex else "I (√W)"); A.set_ylabel(f"Q (×10^{ex} √W)" if ex else "Q (√W)")
        A.set_title(ttl, loc="left", fontsize=10.5)
        A.text(0.0, -0.36, f"{dbm:.2f} dBm, ∠{deg:.2f}°\nI = {z.real:.4e}, Q = {z.imag:.4e} √W\n{note}", transform=A.transAxes, fontsize=8.5, va="top", color=INK)
    ax[row, 0].text(-0.38, 1.16, ("Bistatic: LW1 → UAV → LW2" if pre == "b" else "Monostatic: LW1 → UAV → LW1"), transform=ax[row, 0].transAxes,
                    fontsize=12, fontweight="medium", color=INK)
fig.text(0.5, -0.03, f"t = {T:g} s. Arrow: first sample of the pulse; dots: all 40 chirp samples at the same point. Noise-free, from the engine's logged gains, losses and phases; each panel has its own scale.",
         ha="center", fontsize=9, color=MUTED)
save(fig, "fig2_signal_chain_iq")

# ---------------- 3. one-pulse matched filter
n0 = int(round(T * fs)); fig, ax = plt.subplots(2, 2, figsize=(14, 9.6), gridspec_kw={"hspace": 0.42, "wspace": 0.22})
peaks = {}
for j, k in enumerate(("LW1", "LW2")):
    x = np.asarray(rx[k][n0:n0 + npri], np.complex128)
    pre = "m" if k == "LW1" else "b"; model = amp(F[f"{pre}_rx_dbm"], F[f"{pre}_rx_deg"]) * delayed(tau[k])
    if k == "LW2": model = model + amp(F["p_direct"], ph_direct) * delayed(tau_d)
    ym, yn = mf(x)[: (npri - len(ch)) * up], mf(model)[: (npri - len(ch)) * up]
    r = np.arange(len(ym)) * unit[k]; dm, dn = db(np.abs(ym) ** 2, mf_noise), db(np.abs(yn) ** 2, mf_noise)
    A = ax[0, j]; A.plot(r, dm, color="#9e9e9e", lw=1, label="received pulse (with noise)")
    A.plot(r, dn, color=col[k], lw=1.8, label="noise-free model of the same pulse")
    A.axvline(truth_x[k], color=INK, ls="--", lw=1); A.text(truth_x[k] + 12, 22, f"echo, {truth_x[k]:.1f} m", fontsize=9)
    if k == "LW2": A.axvline(su["baseline_m"], color=MUTED, ls=":", lw=1); A.text(su["baseline_m"] - 12, 22, f"direct path\n{F['p_direct']:.1f} dBm", fontsize=8.5, ha="right", color=MUTED)
    A.set_xlim(0, xmax[k]); A.set_ylim(-15, 40); A.set_xlabel(xlab[k]); A.set_ylabel("MF output (dB above noise)")
    A.set_title(f"{k}: one pulse at t = {T:g} s, correlated with the chirp", loc="left"); A.legend(loc="upper right", fontsize=8.5)
    B = ax[1, j]; w = 140 if k == "LW1" else 260; m = (r > truth_x[k] - w) & (r < truth_x[k] + w)
    B.plot(r[m], dn[m], color=col[k], lw=1.4)
    whole = m & (np.arange(len(r)) % up == 0); interp = m & (np.arange(len(r)) % up != 0)
    B.plot(r[whole], dn[whole], "o", color=INK, ms=6, label=f"whole-sample shift = range bin ({unit[k] * up:.1f} m)")
    B.plot(r[interp], dn[interp], "o", mfc="white", mec=col[k], ms=5, mew=1.4, label=f"4× interpolation point ({unit[k]:.2f} m)")
    B.plot(r[m], dm[m], color="#9e9e9e", lw=1, alpha=0.8, label="received pulse (with noise)")
    B.axvline(truth_x[k], color=INK, ls="--", lw=1)
    kb = int(np.argmax(np.where(m, dn, -99))); a0, b0, c0 = dn[kb - 1], dn[kb], dn[kb + 1]; off = 0.5 * (a0 - c0) / (a0 - 2 * b0 + c0)
    peaks[k] = ((kb + off) * unit[k], r[kb], tau[k] * fs)
    B.text(truth_x[k] + 6, b0 + 1.6, f"true {truth_x[k]:.1f} m (shift {tau[k] * fs:.2f})\ngrid peak {r[kb]:.1f} m, fitted {peaks[k][0]:.1f} m", fontsize=8.5)
    B.set_ylim(b0 - 30, b0 + 6); B.set_xlabel(xlab[k]); B.set_ylabel("MF output (dB above noise)")
    B.set_title(f"{k}: zoom on the echo peak", loc="left"); B.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
save(fig, "fig3_matched_filter")

# ---------------- block containing t (back-to-back 128-pulse blocks, 12.8 ms)
kblk = int(T // (cpi * pri)); b0 = kblk * cpi * npri; tb = b0 / fs; pidx = int(round((T - tb) / pri))
blk = {k: np.asarray(rx[k][b0:b0 + cpi * npri], np.complex128).reshape(cpi, npri) for k in rx}
MF = {k: mf(blk[k]) for k in rx}
nb = {k: int(xmax[k] / unit[k]) + 1 for k in rx}

# ---------------- 4. fast time x slow time
fig, ax = plt.subplots(3, 2, figsize=(14, 12), gridspec_kw={"hspace": 0.42, "wspace": 0.2, "height_ratios": [1, 1, 0.8]})
st = {}
for j, k in enumerate(("LW1", "LW2")):
    nft = 80; raw = db(np.abs(blk[k][:, :nft]) ** 2, sig2)
    A = ax[0, j]; im = A.imshow(raw, aspect="auto", origin="lower", extent=[0, nft / fs * 1e6, 0, cpi], vmin=-10, vmax=15, cmap=SEQ)
    A.axvline(tau[k] * 1e6, color=col[k], ls="--", lw=1.4); A.text(tau[k] * 1e6 + 0.2, cpi - 10, "echo starts", color=INK, fontsize=8.5)
    if k == "LW2": A.axvline(tau_d * 1e6, color=MUTED, ls=":", lw=1.4); A.text(tau_d * 1e6 - 0.2, cpi - 22, "direct starts", color=INK, fontsize=8.5, ha="right")
    A.grid(False); A.set_xlabel("Fast time after each pulse start (µs)"); A.set_ylabel("Pulse number (slow time)")
    A.set_title(f"{k}: received |x|² per sample (dB above noise)", loc="left"); fig.colorbar(im, ax=A, pad=0.01, label="dB")
    M = db(np.abs(MF[k][:, :nb[k]]) ** 2, mf_noise)
    B = ax[1, j]; im = B.imshow(M, aspect="auto", origin="lower", extent=[-unit[k] / 2, (nb[k] - 0.5) * unit[k], 0, cpi], vmin=-10, vmax=30, cmap=SEQ)
    eb = int(round(truth_x[k] / unit[k])); st[k] = MF[k][:, eb]
    B.axvline(eb * unit[k], color=col[k], ls="--", lw=1.2); B.text(eb * unit[k] + 15, cpi - 10, f"echo bin {eb * unit[k]:.1f} m", color=INK, fontsize=8.5)
    B.grid(False); B.set_xlabel(xlab[k]); B.set_ylabel("Pulse number (slow time)")
    B.set_title(f"{k}: after the matched filter, one range profile per pulse", loc="left"); fig.colorbar(im, ax=B, pad=0.01, label="dB")
    s = st[k] / math.sqrt(mf_noise); p = np.arange(cpi)
    D = ax[2, j]; D.plot(p, s.real, color=BLUE, lw=1.3, label="I"); D.plot(p, s.imag, color=ORANGE, lw=1.3, label="Q")
    mod = np.mean(np.abs(s)) * np.exp(1j * (np.angle(s[0]) + 2 * np.pi * truth_f[k] * pri * p))
    D.plot(p, mod.real, color=INK, ls=":", lw=1.2, label=f"I rotating at the logged {truth_f[k]:.1f} Hz")
    D.set_xlabel("Pulse number (slow time, 100 µs apart)"); D.set_ylabel("Echo bin (× noise rms)")
    D.set_title(f"{k}: slow-time samples in the echo bin: {truth_f[k] * pri * 360:.1f}° per pulse", loc="left"); D.legend(loc="upper right", ncol=3, fontsize=8.5)
fig.text(0.5, 0.005, f"Block of 128 pulses starting at {tb:.4f} s (12.8 ms); the pulse sent at {T:g} s is pulse {pidx}.", ha="center", fontsize=9, color=MUTED)
save(fig, "fig4_fast_slow_time")

# ---------------- 5 and 6. Doppler FFT and range-Doppler maps
fd = np.fft.fftshift(np.fft.fftfreq(ndop, d=pri))
def rdmap(M, cancel):
    M = M[:, :]
    if cancel: M = M - M.mean(axis=0, keepdims=True)
    return np.fft.fftshift(np.fft.fft(M * win[:, None], ndop, axis=0), axes=0)
RD = {"LW1": rdmap(MF["LW1"][:, :nb["LW1"]], False), "LW2": rdmap(MF["LW2"][:, :nb["LW2"]], True), "LW2raw": rdmap(MF["LW2"][:, :nb["LW2"]], False)}
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"wspace": 0.18})
dop_est = {}
for j, k in enumerate(("LW1", "LW2")):
    eb = int(round(truth_x[k] / unit[k])); spec = db(np.abs(RD[k][:, eb]) ** 2, rd_noise)
    A = ax[j]; A.plot(fd, spec, color=col[k], lw=1.6)
    i0 = int(np.argmax(spec)); a0, b0_, c0 = spec[i0 - 1], spec[i0], spec[i0 + 1]; off = 0.5 * (a0 - c0) / (a0 - 2 * b0_ + c0)
    dop_est[k] = fd[i0] + off * (fd[1] - fd[0])
    A.axvline(truth_f[k], color=INK, ls="--", lw=1)
    A.text(truth_f[k] + 40, b0_ + 1, f"logged {truth_f[k]:.1f} Hz\npeak bin {fd[i0]:.1f} Hz, fitted {dop_est[k]:.1f} Hz\n{b0_:.1f} dB above noise", fontsize=8.5)
    A.annotate("", (truth_f[k] - 78.1 / 2, b0_ - 4), (truth_f[k] + 78.1 / 2, b0_ - 4), arrowprops=dict(arrowstyle="<->", color=MUTED))
    A.text(truth_f[k], b0_ - 8, "78 Hz", ha="center", fontsize=8, color=MUTED)
    if k == "LW2": A.axvspan(-2 / (cpi * pri), 2 / (cpi * pri), color="#efefef", zorder=0); A.text(0, -12, "canceller\nnotch", ha="center", fontsize=8, color=MUTED)
    A.set_xlim(-1000, 1000); A.set_ylim(-15, b0_ + 8); A.set_xlabel("Doppler (Hz)"); A.set_ylabel("Power (dB above noise)")
    A.set_title(f"{k}: Doppler FFT of the echo bin ({eb * unit[k]:.1f} m), Hann, 512 points", loc="left")
save(fig, "fig5_doppler_fft")

fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"wspace": 0.28})
rd_peaks = {}
for j, (key, k, ttl) in enumerate((("LW1", "LW1", "LW1, monostatic"), ("LW2", "LW2", "LW2, bistatic, zero-Doppler canceller on"), ("LW2raw", "LW2", "LW2, bistatic, canceller off"))):
    P = db(np.abs(RD[key]) ** 2, rd_noise); keep = np.abs(fd) <= 1000
    A = ax[j]; im = A.imshow(P[keep], aspect="auto", origin="lower", cmap=SEQ, vmin=0, vmax=45,
                             extent=[-unit[k] / 2, (nb[k] - 0.5) * unit[k], fd[keep][0] - (fd[1] - fd[0]) / 2, fd[keep][-1] + (fd[1] - fd[0]) / 2])
    A.add_patch(Circle((truth_x[k], truth_f[k]), 0.04 * xmax[k], fill=False, ec=ORANGE if k == "LW1" else BLUE, lw=2))
    d, rr = np.unravel_index(np.argmax(P), P.shape); rd_peaks[key] = (rr * unit[k], fd[d], P[d, rr])
    A.grid(False); A.set_xlabel(xlab[k]); A.set_ylabel("Doppler (Hz)"); A.set_title(ttl, loc="left")
    A.text(0.02, 0.03, f"max cell: {rr * unit[k]:.1f} m, {fd[d]:.1f} Hz, {P[d, rr]:.1f} dB\nlogged echo: {truth_x[k]:.1f} m, {truth_f[k]:.1f} Hz (circle)",
           transform=A.transAxes, fontsize=8.5, color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=3))
    fig.colorbar(im, ax=A, pad=0.01, label="dB above noise")
fig.text(0.5, -0.02, f"Range–Doppler maps of the 128-pulse block starting at {tb:.4f} s. Range grid 4× interpolated; Doppler 512-point FFT (19.5 Hz bins, 78 Hz resolution).",
         ha="center", fontsize=9, color=MUTED)
save(fig, "fig6_range_doppler")
json.dump({"t": T, "block_start": tb, "pulse_in_block": pidx, "mf_peaks": peaks, "dop_est": dop_est, "rd_peaks": rd_peaks},
          open(f"{a.out}/summary.json", "w"), indent=1, default=float)
print(json.dumps({"mf_peaks": peaks, "dop_est": dop_est, "rd_peaks": rd_peaks}, default=float))
