#!/usr/bin/env python3
"""The transmitted LFM chirp: time domain, instantaneous frequency, spectrum (with the Hamming range window across the
swept band) and the compressed pulse on a range axis, unweighted and Hamming-weighted.

  python3 tools/plot_chirp.py --wave scenario/waveforms/lfm_3p2MHz --out out/results/chirp_time_fft.png
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from plot_results import sigmf  # noqa: E402

C = 299792458.0
ap = argparse.ArgumentParser(); ap.add_argument("--wave", default="scenario/waveforms/lfm_3p2MHz")
ap.add_argument("--out", default="out/results/chirp_time_fft.png"); a = ap.parse_args()
wf, meta = sigmf(a.wave); fs = meta["global"]["core:sample_rate"]
on = np.abs(wf[:4000]) > 0; i0 = int(np.argmax(on)); n = int(np.argmax(~on[i0:]))
p = np.asarray(wf[i0:i0 + n], complex); t = np.arange(n) / fs
inst = np.diff(np.unwrap(np.angle(p))) * fs / (2 * np.pi)
B = abs(np.polyfit(np.arange(n - 1), inst, 1)[0]) * n; fc0 = inst.mean(); T = n / fs

N = 8192
P = np.fft.fftshift(np.fft.fft(p, N)); f = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))
PdB = 20 * np.log10(np.abs(P) / np.abs(P).max())
u = (f - fc0) / B; W = np.where(np.abs(u) <= 0.5, 0.54 + 0.46 * np.cos(2 * np.pi * u), 0.0)

def compress(weighted, up=64):
    nf = 512; P0 = np.fft.fft(p, nf); ff = np.fft.fftfreq(nf, 1 / fs); uu = (ff - fc0) / B
    H = np.conj(P0) * (np.where(np.abs(uu) <= 0.5, 0.54 + 0.46 * np.cos(2 * np.pi * uu), 0.0) if weighted else 1.0)
    Y = P0 * H; Z = np.zeros(nf * up, complex); Z[:nf // 2] = Y[:nf // 2]; Z[-nf // 2:] = Y[nf // 2:]
    y = np.roll(np.abs(np.fft.ifft(Z)) * up, nf * up // 2)
    k = np.arange(len(y)) - nf * up // 2
    rng = k / (fs * up) * C / 2                                   # monostatic range offset [m]
    return rng, y

INK, BLUE, CORAL, TEAL, MUTED = "#2C2C2A", "#257de0", "#D85A30", "#0F6E56", "#888780"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.labelsize": 16})
fig, ax = plt.subplots(2, 2, figsize=(17, 11.5), gridspec_kw={"hspace": 0.38, "wspace": 0.42})

A = ax[0, 0]; tt = t * 1e6
A.plot(tt, p.real, color=BLUE, lw=1.4, marker="o", ms=6, mfc="white", label="I")
A.plot(tt, p.imag, color=CORAL, lw=1.4, marker="o", ms=6, mfc="white", label="Q")
A.set_xlabel("Time (µs)"); A.set_ylabel("Amplitude"); A.set_ylim(-1.35, 1.35)
A.set_title(f"Time domain: {n} samples at {fs / 1e6:g} MS/s = {T * 1e6:g} µs", loc="left")
A.legend(loc="upper right", ncol=2, frameon=False)

A = ax[0, 1]
A.plot((tt[:-1] + tt[1:]) / 2, inst / 1e6, color=INK, lw=1.6, marker="o", ms=6, mfc="white")
A.set_xlabel("Time (µs)"); A.set_ylabel("Instantaneous frequency (MHz)")
A.set_title(f"Linear sweep: {B / 1e6:.2f} MHz in {T * 1e6:g} µs ({B / T / 1e12:.2f} MHz/µs)", loc="left")

A = ax[1, 0]
A.plot(f / 1e6, PdB, color=INK, lw=1.6, label="Chirp spectrum")
A2 = A.twinx(); A2.plot(f / 1e6, W, color=TEAL, lw=2, ls="--", label="Hamming window across B")
A2.set_ylim(0, 1.15); A2.set_ylabel("Window weight", color=TEAL); A2.tick_params(axis="y", colors=TEAL)
for e in (fc0 - B / 2, fc0 + B / 2):
    A.axvline(e / 1e6, color=MUTED, lw=1, ls=":")
A.set_xlim(-fs / 2e6, fs / 2e6); A.set_ylim(-40, 3)
A.set_xlabel("Frequency (MHz)"); A.set_ylabel("Magnitude (dB)")
A.set_title(f"Spectrum: B = {B / 1e6:.1f} MHz of {fs / 1e6:g} MHz sampled", loc="left")
h1, l1 = A.get_legend_handles_labels(); h2, l2 = A2.get_legend_handles_labels()
A.legend(h1 + h2, l1 + l2, loc="lower center", frameon=False, fontsize=13)

A = ax[1, 1]
for weighted, col, lab in ((False, INK, "Matched filter"), (True, TEAL, "Hamming-weighted")):
    r, y = compress(weighted)
    ref = compress(False)[1].max()
    A.plot(r, 20 * np.log10(y / ref + 1e-9), color=col, lw=2, label=lab)
dr = C / (2 * B)
A.axvspan(-dr / 2, dr / 2, color=MUTED, alpha=0.12, lw=0)
A.set_xlim(-400, 400); A.set_ylim(-45, 3); A.set_xlabel("Range offset (m)"); A.set_ylabel("Output (dB)")
A.set_title(f"Compressed pulse: c/2B = {dr:.1f} m (shaded)", loc="left")
A.legend(loc="upper right", frameon=False, fontsize=13)
for A in fig.axes:
    A.grid(color="#e2e2e2", lw=0.7)
fig.savefig(a.out, dpi=150, bbox_inches="tight"); print("wrote", a.out, f"B={B / 1e6:.3f} MHz centre={fc0 / 1e6:.3f} MHz")
