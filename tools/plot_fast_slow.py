#!/usr/bin/env python3
"""Fast-time x slow-time view of one 128-pulse block at LW1 and LW2, from the visualizer data files:
raw |x|^2, the same after the matched filter, and the slow-time samples in the echo's range bin.
  python3 tools/plot_fast_slow.py --data <folder with cpi.json, frames.json, setup.json> --t 27.5"""
import argparse, base64, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--t", type=float, default=27.5)
ap.add_argument("--out", default="out/plots/fast_slow_time.png"); a = ap.parse_args()
L = lambda n: json.load(open(f"{a.data}/{n}.json"))["rows"]
su = L("setup")[0]; cpi = min(L("cpi"), key=lambda r: abs(r["t"] - a.t)); fr = min(L("frames"), key=lambda r: abs(r["t"] - cpi["t"]))
u8 = lambda s, shp: np.frombuffer(base64.b64decode(s), np.uint8).reshape(shp) * su["rd_db_per_code"] + su["rd_db_offset"]
f32 = lambda s: (lambda v: v[0::2] + 1j * v[1::2])(np.frombuffer(base64.b64decode(s), "<f4").astype(float))
fs, pri, n = su["fs_hz"], su["pri_us"] * 1e-6, int(su["cpi_pulses"]); nft = int(su["ft_samples"])
fig, ax = plt.subplots(3, 2, figsize=(13, 11), gridspec_kw={"hspace": 0.42, "wspace": 0.22, "height_ratios": [1, 1, 0.8]})
for j, (k, lab, path, dop, unit) in enumerate((("lw1", "LW1, monostatic", fr["path_mono"] / 2, fr["dop_mono"], "range (m)"),
                                               ("lw2", "LW2, bistatic", fr["path_bi"], fr["dop_bi"], "bistatic path R₁+R₂ (m)"))):
    nb, step = su[f"rd_bins_{k}"], su[f"rd_step_{k}_m"]
    raw = u8(cpi[f"ft_{k}"], (n, nft)); mf = u8(cpi[f"mf_{k}"], (n, nb)); st = f32(cpi[f"st_{k}"])
    tau = (fr["path_mono"] if k == "lw1" else fr["path_bi"]) / 299792458 * 1e6
    im = ax[0, j].imshow(raw, aspect="auto", origin="lower", extent=[0, nft / fs * 1e6, 0, n], vmin=-10, vmax=20, cmap="viridis")
    ax[0, j].axvspan(tau, tau + su["pulse_us"], ymin=0, ymax=0.04, color="r")
    if k == "lw2": ax[0, j].axvspan(su["baseline_m"] / 299792458 * 1e6, su["baseline_m"] / 299792458 * 1e6 + su["pulse_us"], ymin=0.96, ymax=1, color="w")
    ax[0, j].set(xlabel="fast time after the pulse start (µs)", ylabel="pulse (slow time)", title=f"{lab}: received |x|², dB above noise")
    fig.colorbar(im, ax=ax[0, j], pad=0.01)
    im = ax[1, j].imshow(mf, aspect="auto", origin="lower", extent=[-step / 2, (nb - .5) * step, 0, n], vmin=-10, vmax=35, cmap="viridis")
    ax[1, j].axvline(cpi[f"st_bin_{k}_m"], color="r", lw=0.8, ls="--")
    ax[1, j].set(xlabel=unit, ylabel="pulse (slow time)", title=f"{lab}: after the matched filter, dB above noise")
    fig.colorbar(im, ax=ax[1, j], pad=0.01)
    pk = np.arange(n); ax[2, j].plot(pk, st.real, label="I"); ax[2, j].plot(pk, st.imag, label="Q")
    model = np.abs(st).mean() * np.exp(1j * (np.angle(st[0]) + 2 * np.pi * dop * pri * pk))
    ax[2, j].plot(pk, model.real, "k:", lw=1, label=f"rotation at the logged {dop:.1f} Hz")
    ax[2, j].set(xlabel="pulse (slow time, 100 µs apart)", ylabel="× noise rms", title=f"{lab}: slow-time samples in the echo bin ({cpi[f'st_bin_{k}_m']:.1f} m)")
    ax[2, j].legend(fontsize=8, loc="upper right", ncol=3); ax[2, j].grid(alpha=.3)
fig.suptitle(f"128-pulse block starting at {cpi['t']} s (12.8 ms): fast time across, slow time up", fontsize=12)
fig.savefig(a.out, dpi=120, bbox_inches="tight"); print("wrote", a.out)
