#!/usr/bin/env python3
"""Transmitted pulse at LW1, combined pulse at LW2, and the isolated echo vs the phasor model.
  python3 tools/pulse_check.py --t 16.772"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--t", type=float, required=True)
ap.add_argument("--config", default="scenario/global.json"); a = ap.parse_args()
C = P.C; S = P.Scenario(a.config); t, fs = a.t, 4e6
tl = S.pl.time_s.iloc[(S.pl.time_s - t).abs().argmin()]; pl, pdf = S.pl[S.pl.time_s == tl], S.pd[S.pd.time_s == tl]
row = lambda df, l, k: df[(df.link == l) & (df.kind == k)].iloc[0]
ph = lambda dbm, deg: np.sqrt(10 ** ((dbm - 30) / 10)) * np.exp(1j * np.radians(deg))
d_ph = ph(row(pl, S.direct_link, "direct").rx_power_dbm, row(pdf, S.direct_link, "direct").phase_deg)
e_ph = ph(row(pl, S.bi_link, "echo_total").rx_power_dbm, row(pdf, S.bi_link, "echo_total").phase_deg)
tau_d, tau_e = row(pdf, S.direct_link, "direct").distance_m / C, row(pdf, S.bi_link, "echo_total").distance_m / C
pt = np.sqrt(10 ** ((S.nodes[S.tx]["tx"]["power_dbm"] - 30) / 10))
wf, _ = P.sigmf("scenario/waveforms/lfm_3p2MHz")
full, _ = P.sigmf("out_noiseless/LW2_rx"); dironly, _ = P.sigmf("out_noiseless_direct/LW2_rx")
n0 = int(round(t * fs)); idx = np.arange(n0 - 8, n0 + 56); tt = (idx - n0) / fs * 1e6
tx = pt * np.asarray(wf[idx % len(wf)], complex)
def delayed(x, tau, N=8192):  # ideal band-limited fractional delay
    X = np.fft.fft(x, N); f = np.fft.fftfreq(N, 1 / fs)
    return np.fft.ifft(X * np.exp(-2j * np.pi * f * tau))[:len(x)]
rx, rxd = np.asarray(full[idx], np.complex128), np.asarray(dironly[idx], np.complex128); echo_iq = rx - rxd
echo_model = e_ph / pt * delayed(tx, tau_e)
on = (tt > tau_e * 1e6 + 1) & (tt < tau_d * 1e6 + 9)
err = np.abs(echo_iq[on] - echo_model[on]).max() / abs(e_ph)
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True, gridspec_kw={"hspace": 0.38})
ax[0].plot(tt, tx.real, ".-", lw=.8, ms=3, label="I"); ax[0].plot(tt, tx.imag, ".-", lw=.8, ms=3, label="Q")
ax[0].axvspan(0, 10, color="C2", alpha=.12, label="pulse on (10 µs)")
ax[0].set_ylabel("√W"); ax[0].set_title(f"1. Transmitted at {S.tx}: pulse starts at t = {t} s", fontsize=10)
ax[1].plot(tt, rx.real * 1e5, ".-", lw=.8, ms=3, label="I"); ax[1].plot(tt, rx.imag * 1e5, ".-", lw=.8, ms=3, label="Q")
ax[1].axvspan(tau_d * 1e6, tau_d * 1e6 + 10, color="C0", alpha=.12, label=f"direct arrives +{tau_d*1e6:.3f} µs")
ax[1].axvline(tau_e * 1e6, color="C3", lw=1, ls="--", label=f"echo arrives +{tau_e*1e6:.3f} µs")
ax[1].set_ylabel("×10⁻⁵ √W"); ax[1].set_title(f"2. Received at {S.bi}, combined (noise-free)", fontsize=10)
ax[2].plot(tt, echo_iq.real * 1e8, ".", ms=5, color="C0", label="I: echo in received samples (with − without drone)")
ax[2].plot(tt, echo_iq.imag * 1e8, ".", ms=5, color="C1", label="Q: echo in received samples")
ax[2].plot(tt, echo_model.real * 1e8, "-", color="C0", lw=.9, label="I: echo phasor × delayed transmitted pulse")
ax[2].plot(tt, echo_model.imag * 1e8, "-", color="C1", lw=.9, label="Q: echo phasor × delayed transmitted pulse")
ax[2].set_ylabel("×10⁻⁸ √W"); ax[2].set_xlabel(f"time after t = {t} s [µs]")
ax[2].set_title(f"3. Echo at {S.bi}, {20*np.log10(abs(d_ph)/abs(e_ph)):.1f} dB below direct: matches phasor model to {err*100:.2f}%", fontsize=10)
for x in ax:
    x.grid(alpha=.3); x.legend(fontsize=8, loc="upper right")
out = f"out/plots/pulse_t{t:g}.png"; fig.savefig(out, dpi=130, bbox_inches="tight"); print("wrote", out, f"(echo model error {err*100:.2f}%)")
