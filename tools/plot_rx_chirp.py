#!/usr/bin/env python3
"""Received baseband chirp at LW1 and LW2 for one pulse: I and Q (noise-free model from the logged values),
its instantaneous frequency, and the recorded samples with noise.
  python3 tools/plot_rx_chirp.py --data <visualizer data folder> --t 27.3 --out out/results/rx_chirp_t27.3.png"""
import argparse, base64, json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--t", type=float, default=27.3)
ap.add_argument("--out", default="out/results/rx_chirp.png"); a = ap.parse_args()
L = lambda n: json.load(open(os.path.join(a.data, f"{n}.json")))["rows"]
su = L("setup")[0]; fr = min(L("frames"), key=lambda r: abs(r["t"] - a.t))
C, fs = 299792458.0, su["fs_hz"]; us = 1e6 / fs
cb = np.frombuffer(base64.b64decode(su["chirp_b64"]), "<f4").reshape(-1, 2); ch = cb[:, 0] + 1j * cb[:, 1]
def delayed(tau, n, amp, deg, up=1):                      # band-limited delayed chirp, sampled up× finer
    N = 1024; X = np.fft.fft(np.r_[ch, np.zeros(N - len(ch))]); f = np.fft.fftfreq(N)
    X = X * np.exp(-2j * np.pi * f * tau)
    if up > 1:
        Z = np.zeros(N * up, complex); h = N // 2; Z[:h] = X[:h]; Z[-h:] = X[h:]; x = np.fft.ifft(Z) * up
    else:
        x = np.fft.ifft(X)
    return x[:n * up] * amp * np.exp(1j * math.radians(deg))
amp = lambda dbm: math.sqrt(10 ** ((dbm - 30) / 10))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdbdbd",
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(3, 2, figsize=(13, 9.4), gridspec_kw={"hspace": 0.5, "wspace": 0.22})
n, up = 72, 16                                            # 18 µs of samples
for j, (rx, k, pre, path, col) in enumerate((("LW1", "lw1", "m", "path_mono", BLUE), ("LW2", "lw2", "b", "path_bi", ORANGE))):
    tau = fr[path] / C * fs
    e = delayed(tau, n, amp(fr[f"{pre}_rx_dbm"]), fr[f"{pre}_rx_deg"], up)
    if rx == "LW2":
        e = e + delayed(su["baseline_m"] / C * fs, n, amp(fr["p_direct"]), su["direct_phase_deg"], up)
    t = np.arange(n * up) / up * us
    s = 1e9                                              # nV-scale units: × 10⁻⁹ √W
    A = ax[0, j]; A.plot(t, e.real * s, color=col, lw=1.4, label="I"); A.plot(t, e.imag * s, color=col, lw=1.1, ls="--", alpha=0.75, label="Q")
    A.axvspan(tau * us, tau * us + len(ch) * us, color=col, alpha=0.07, lw=0)
    A.set_title(f"{rx}: received baseband chirp, noise-free (t = {fr['t']:.2f} s)", loc="left", fontsize=10.5)
    A.set_ylabel("× 10⁻⁹ √W"); A.set_xlabel("fast time after the pulse start (µs)"); A.legend(loc="upper right", frameon=False, ncol=2); A.set_xlim(0, t[-1])
    ph = np.unwrap(np.angle(e)); fi = np.gradient(ph, t) / (2 * np.pi)            # MHz, since t is in µs
    win = (t > tau * us + 0.3) & (t < tau * us + len(ch) * us - 0.3)
    B = ax[1, j]; B.plot(t[win], fi[win], color=col, lw=1.6)
    B.axhline(0, color="#bdbdbd", lw=0.8); B.set_ylim(-2.2, 2.2); B.set_xlim(0, t[-1])
    B.set_title(f"{rx}: instantaneous frequency of the received chirp", loc="left", fontsize=10.5)
    B.set_ylabel("frequency (MHz)"); B.set_xlabel("fast time after the pulse start (µs)")
    raw = np.frombuffer(base64.b64decode(fr[f"iq_{k}"]), "<i2").reshape(-1, 2) * fr[f"iq_scale_{k}"]
    x = raw[:n, 0] + 1j * raw[:n, 1]; tn = np.arange(n) * us
    D = ax[2, j]; D.plot(tn, x.real * s, color=MUTED, lw=1, marker="o", ms=2.5, label="I recorded")
    D.plot(tn, x.imag * s, color=MUTED, lw=0.8, ls="--", alpha=0.7, label="Q recorded")
    D.plot(t, e.real * s, color=col, lw=1.4, label="I noise-free")
    D.set_title(f"{rx}: recorded samples with noise (4 MS/s)", loc="left", fontsize=10.5)
    D.set_ylabel("× 10⁻⁹ √W"); D.set_xlabel("fast time after the pulse start (µs)"); D.legend(loc="upper right", frameon=False, ncol=3, fontsize=8.5); D.set_xlim(0, t[-1])
os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out)
