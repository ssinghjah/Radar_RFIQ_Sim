#!/usr/bin/env python3
"""Plots for an echo_twin run, organised around the receivers: the transmitter that also receives
its own echo (monostatic) and the receive-only node (bistatic). Node roles come from the configs.

  python3 tools/plot_results.py --config scenario/global.json [--noiseless scenario/global_noiseless.json]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = 299792458.0
KT0 = 1.380649e-23 * 290.0
LINK_STYLE = {"direct": "-", "hop_tx_target": "-", "hop_target_rx": "--", "echo_total": "-"}


def jload(p):
    return json.loads("\n".join(ln.split("//")[0] for ln in open(p)))


class _CI16:
    """Read-only view of a ci16_le recording that returns complex samples in sqrt(W), like the cf32 memmap."""
    def __init__(self, path, scale):
        self.v = np.memmap(path, dtype="<i2", mode="r"); self.scale = scale

    def __len__(self):
        return len(self.v) // 2

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, st = k.indices(len(self)); assert st == 1
            w = np.asarray(self.v[2 * a:2 * b], np.float32).reshape(-1, 2)
            return (w[:, 0] + 1j * w[:, 1]).astype(np.complex64) * self.scale
        k = np.asarray(k)
        return (self.v[2 * k].astype(np.float32) + 1j * self.v[2 * k + 1]).astype(np.complex64) * self.scale


def sigmf(base):
    meta = json.load(open(base + ".sigmf-meta"))
    dt = meta["global"]["core:datatype"]
    if dt == "ci16_le":
        return _CI16(base + ".sigmf-data", meta["global"].get("echo_twin:sqrt_watt_per_lsb", 1.0)), meta
    assert dt == "cf32_le"
    return np.memmap(base + ".sigmf-data", dtype=np.complex64, mode="r"), meta


def wrap_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def compass(vx, vy):
    return ["E", "NE", "N", "NW", "W", "SW", "S", "SE"][int(np.round(np.degrees(np.arctan2(vy, vx)) / 45.0)) % 8]


class Scenario:
    def __init__(self, cfg_path, noiseless_cfg=None):
        self.g = jload(cfg_path)
        d = os.path.dirname(cfg_path)
        self.out = os.path.normpath(os.path.join(d, self.g["simulation"]["output_dir"]))
        self.clean_out = None
        if noiseless_cfg:
            gn = jload(noiseless_cfg)
            self.clean_out = os.path.normpath(os.path.join(os.path.dirname(noiseless_cfg), gn["simulation"]["output_dir"]))
        self.nodes = {}
        for nf in self.g["nodes"]:
            p = os.path.normpath(os.path.join(d, nf))
            n = jload(p)
            n["_dir"] = os.path.dirname(p)
            home = open(os.path.normpath(os.path.join(n["_dir"], n["trajectory_file"]))).read().split("\n")[1].split()
            n["_gps"] = (float(home[8]), float(home[9]), float(home[10]))  # lat, lon, alt MSL of home
            self.nodes[n["name"]] = n
        # roles: transmitter, its own (monostatic) receiver, receive-only (bistatic) node, RCS target
        self.tx = next(k for k, n in self.nodes.items() if n.get("tx"))
        self.mono = self.tx if self.nodes[self.tx].get("rx") else None
        self.bi = next(k for k, n in self.nodes.items() if n.get("rx") and k != self.tx)
        self.tgt = next(k for k, n in self.nodes.items() if n.get("type") == "rcs")
        self.direct_link = f"{self.tx}->{self.bi}"
        self.mono_link = f"{self.tx}->{self.tgt}->{self.mono}"
        self.bi_link = f"{self.tx}->{self.tgt}->{self.bi}"
        self.traj = pd.read_csv(os.path.join(self.out, "trajectories.csv"))
        self.pl = pd.read_csv(os.path.join(self.out, "path_loss.csv"))
        self.pd = pd.read_csv(os.path.join(self.out, "phase_doppler.csv"))
        self.figdir = os.path.join(self.out, "plots")
        os.makedirs(self.figdir, exist_ok=True)
        self.legs = self._legs()
        self.pattern = None
        for n in self.nodes.values():
            for r in ("tx", "rx"):
                if n.get(r) and n[r].get("antenna_pattern_file") and self.pattern is None:
                    self.pattern = os.path.normpath(os.path.join(n["_dir"], n[r]["antenna_pattern_file"]))
        self.hpbw_az = 0.0
        if self.pattern:
            t = np.loadtxt(self.pattern, delimiter=",", comments="#")
            cut = t[t[:, 1] == 0]
            cut = cut[np.argsort(cut[:, 0])]
            pk = np.interp(0, cut[:, 0], cut[:, 2])
            right = cut[cut[:, 0] >= 0]
            self.hpbw_az = 2 * right[np.argmax(right[:, 2] < pk - 3), 0]

    def _legs(self):  # mission segments of the target, from its velocity
        d = self.traj[self.traj.node == self.tgt]
        t, v = d.time_s.values, d[["vx", "vy", "vz"]].values
        cut = np.nonzero(np.linalg.norm(np.diff(v, axis=0), axis=1) > 0.5)[0] + 1
        bounds = [t[0]] + [t[i] for i in cut] + [t[-1]]
        legs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 0.2:
                continue
            vm = v[(t >= a) & (t < b)].mean(axis=0)
            if np.linalg.norm(vm) < 0.3:
                lab = "hover"
            elif abs(vm[2]) > np.hypot(vm[0], vm[1]):
                lab = "climb" if vm[2] > 0 else "descend"
            else:
                lab = f"fly {compass(vm[0], vm[1])}"
            legs.append((round(a, 2), round(b, 2), lab))
        return legs

    def mark_legs(self, ax, text=True):
        for a, b, lab in self.legs:
            ax.axvline(a, color="0.4", ls=":", lw=.8)
            if text:
                ax.text((a + b) / 2, 0.98, lab, transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=8, color="0.3")

    def rx_title(self, rx):
        return f"{rx} (monostatic: transmits, receives its own echo)" if rx == self.mono else f"{rx} (bistatic receiver)"

    def save(self, fig, name):
        p = os.path.join(self.figdir, name)
        fig.savefig(p, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("wrote", p)

    def truth(self, link, kind, col, t):
        d = self.pd[(self.pd.link == link) & (self.pd.kind == kind)]
        return np.interp(t, d.time_s.values, d[col].values)

    def power(self, link, kind, t):
        d = self.pl[(self.pl.link == link) & (self.pl.kind == kind)]
        return np.interp(t, d.time_s.values, d.rx_power_dbm.values)

    def noise_dbm(self, rx):
        r = self.nodes[rx]["rx"]
        return 10 * np.log10(KT0 * 10 ** (r["noise_figure_db"] / 10) * r["sample_rate_hz"]) + 30

    def paths_into(self, rx):  # (link, kind) of every path rendered at receiver rx
        out = [] if rx == self.tx else [(self.direct_link, "direct")]
        return out + [(self.mono_link if rx == self.mono else self.bi_link, "echo_total")]


# ----------------------------------------------------------------------------- logged quantities
def plot_geometry(s, t_mark=None):
    """Top view and distances; the instant t_mark (if given) is circled. No title or legend."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    u = s.traj[s.traj.node == s.tgt]
    r = u.iloc[(u.time_s - t_mark).abs().argmin()] if t_mark is not None else None
    for name, d in s.traj.groupby("node"):
        if name == s.tgt:
            continue
        x0, y0 = d.x_east_m.iloc[0], d.y_north_m.iloc[0]
        ax[0].plot(x0, y0, "^" if name == s.tx else "s", ms=12, color="C0" if name == s.tx else "C1", zorder=3)
        role = "Tx + Rx" if name == s.mono else "Rx"
        ax[0].annotate(f"{name} ({role})", (x0, y0), textcoords="offset points", xytext=(0, 12), ha="center")
        ant = (s.nodes[name].get("rx") or s.nodes[name].get("tx") or {})
        if ant.get("antenna_pattern_file"):
            b, L = np.radians(ant.get("antenna_bearing_deg", 0.0)), 160.0
            ax[0].annotate("", (x0 + L * np.sin(b), y0 + L * np.cos(b)), (x0, y0),
                           arrowprops=dict(arrowstyle="->", color="k", lw=1.2))
    sc = ax[0].scatter(u.x_east_m[::200], u.y_north_m[::200], c=u.time_s[::200], s=6, cmap="viridis", zorder=2)
    fig.colorbar(sc, ax=ax[0], label="time [s]", shrink=0.6)
    ax[0].plot(u.x_east_m.iloc[0], u.y_north_m.iloc[0], "o", mfc="none", mec="k", ms=8, zorder=3)
    ax[0].annotate("take-off / landing (origin)", (u.x_east_m.iloc[0], u.y_north_m.iloc[0]), textcoords="offset points",
                   xytext=(0, -16), ha="center", fontsize=8)
    if r is not None:
        ax[0].plot(r.x_east_m, r.y_north_m, "o", mfc="none", mec="r", mew=2, ms=16, zorder=4)
        ax[0].annotate(f"t = {r.time_s:g} s", (r.x_east_m, r.y_north_m), textcoords="offset points", xytext=(0, 14),
                       ha="center", fontsize=9, color="r")
    ax[0].set_xlabel("East of take-off point [m]"); ax[0].set_ylabel("North of take-off point [m]")
    ax[0].set_aspect("equal"); ax[0].grid(alpha=.3)
    xs_ = np.r_[s.traj.x_east_m.min(), s.traj.x_east_m.max()]; ys_ = np.r_[s.traj.y_north_m.min(), s.traj.y_north_m.max()]
    span = max(np.ptp(xs_), np.ptp(ys_)) * 0.6 + 60
    ax[0].set_xlim(xs_.mean() - span, xs_.mean() + span); ax[0].set_ylim(ys_.mean() - span * 0.55, ys_.mean() + span * 0.55)
    for k, other in enumerate((s.tx, s.bi)):
        p = s.traj[s.traj.node == other].iloc[0]
        dist = np.sqrt((u.x_east_m - p.x_east_m) ** 2 + (u.y_north_m - p.y_north_m) ** 2 + (u.z_up_m - p.z_up_m) ** 2)
        ax[1].plot(u.time_s, dist, color=f"C{k}")
        j = int(len(u) * (0.12 if k == 0 else 0.30))
        ax[1].annotate(f"distance to {other}", (u.time_s.iloc[j], dist.iloc[j]), textcoords="offset points",
                       xytext=(8, -4 if k == 0 else 6), fontsize=9, color=f"C{k}")
        if r is not None:
            ax[1].plot(r.time_s, dist.loc[r.name], "o", mfc="none", mec="r", mew=2, ms=11)
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("UAV distance [m]"); ax[1].grid(alpha=.3)
    a2 = ax[1].twinx(); a2.plot(u.time_s, u.z_up_m, "C2--", lw=1); a2.set_ylabel("UAV altitude above ground [m] (dashed)", color="C2")
    a2.set_ylim(0, u.z_up_m.max() * 1.25)
    s.mark_legs(ax[1])
    s.save(fig, "01_scenario_geometry.png")


def plot_path_loss_at_receivers(s):
    fig, ax = plt.subplots(5, 2, figsize=(15, 18.5), sharex=True, gridspec_kw={"hspace": 0.34, "wspace": 0.38})
    for col, rx in enumerate([s.mono, s.bi]):
        pl = s.pl[s.pl.rx == rx]
        a = ax[0, col]                                   # path length of the echo (and the direct path at the bistatic receiver)
        e = pl[pl.kind == "echo_total"]
        a.plot(e.time_s, e.distance_m, lw=2, label=("monostatic path 2R1 " if rx == s.tx else "bistatic path R1+R2 ") + e.link.iloc[0])
        for _, d in pl[pl.kind == "direct"].groupby("link"):
            a.plot(d.time_s, d.distance_m, "--", lw=1.5, label=f"direct {d.tx.iloc[0]}->{rx} (baseline)")
        a.set_ylabel("path length [m]")
        a.set_title(f"{s.rx_title(rx)}\n{'monostatic' if rx == s.tx else 'bistatic'} path length", fontsize=10)
        a = ax[1, col]
        for kind in ("direct", "hop_tx_target", "hop_target_rx"):
            for link, d in pl[pl.kind == kind].groupby("link"):
                if kind == "direct":
                    a.plot(d.time_s, d.path_loss_db, "-", lw=2, label=f"direct {d.tx.iloc[0]}->{rx}")
                elif kind == "hop_tx_target":
                    a.plot(d.time_s, d.path_loss_db, "-", lw=3, alpha=.5, label=f"hop 1 {d.tx.iloc[0]}->{d.target.iloc[0]}")
                else:
                    a.plot(d.time_s, d.path_loss_db, "--", label=f"hop 2 {d.target.iloc[0]}->{rx}"
                           + (" (= hop 1, same path)" if rx == s.tx else ""))
        a.set_ylabel("path loss [dB]")
        a.set_title("path loss of each link arriving here", fontsize=10)

        a = ax[2, col]
        for link, d in pl[pl.kind.isin(["direct", "echo_total"])].groupby("link"):
            kind = d.kind.iloc[0]
            a.plot(d.time_s, d.rx_power_dbm, lw=2 if kind == "direct" else 1.5,
                   label=f"{'direct' if kind == 'direct' else 'echo'} {link}")
        a.axhline(s.noise_dbm(rx), color="k", ls="--", lw=1, label=f"noise kT·F·B = {s.noise_dbm(rx):.1f} dBm")
        a.set_ylabel("received power [dBm]")
        a.set_title("received power per path = Pt + Gt + Gr - PL (echo: - PL1 - PL2 + 10log10(4 pi sigma/lambda^2))",
                    fontsize=10)

        a = ax[3, col]
        e = pl[pl.kind == "echo_total"]
        a.plot(e.time_s, e.path_loss_db, label="echo net loss = PL1 + PL2 - G_sigma (left)")
        a.set_ylabel("echo net loss [dB]")
        a2 = a.twinx()
        a2.plot(e.time_s, e.rcs_dbsm, "C1", lw=1, label="RCS seen (right)")
        a2.set_ylabel("RCS [dBsm]")
        a2.legend(fontsize=8, loc="lower right")
        a.set_title(f"echo {e.link.iloc[0]}: net two-hop loss and the RCS it sees", fontsize=10)

        a = ax[4, col]
        for link, d in pl[pl.kind.isin(["direct", "echo_total"])].groupby("link"):
            kind = "direct" if d.kind.iloc[0] == "direct" else "echo"
            far = d.rx.iloc[0] if kind == "direct" else d.target.iloc[0]
            near = d.tx.iloc[0] if kind == "direct" else d.target.iloc[0]
            a.plot(d.time_s, d.tx_gain_dbi, "-", label=f"{kind}: Gt of {d.tx.iloc[0]} toward {far}")
            a.plot(d.time_s, d.rx_gain_dbi, "--", label=f"{kind}: Gr of {rx} toward {near}")
        a.set_ylabel("antenna gain [dBi]")
        a.set_title("antenna gain toward the far end of each link (Yagi pattern)", fontsize=10)
        a.set_xlabel("time [s]")
        for r in range(5):
            s.mark_legs(ax[r, col], text=(r == 0))
            ax[r, col].grid(alpha=.3)
            ax[r, col].legend(fontsize=8, loc="center left" if r in (2, 4) else ("lower right" if rx == s.tx else "center") if r == 0 else "lower left")
    s.save(fig, f"02_path_loss_at_{s.mono}_and_{s.bi}.png")


def plot_received_iq(s, t_snap=10.0, ncpi=128):
    tx = s.nodes[s.tx]["tx"]
    wf, _ = sigmf(os.path.normpath(os.path.join(s.nodes[s.tx]["_dir"], tx["iq_file"])).replace(".sigmf-meta", ""))
    fs = tx["sample_rate_hz"]
    on = np.abs(wf[:400000]) > 0
    npri = int(np.nonzero(on[1:] & ~on[:-1])[0][0] + 1)
    pulse = np.asarray(wf[:np.nonzero(on[:npri])[0][-1] + 1], dtype=np.complex128)
    pri = npri / fs
    k0 = int(round(t_snap / pri))
    t0 = k0 * pri
    fig, ax = plt.subplots(3, 2, figsize=(15, 12.5), gridspec_kw={"hspace": 0.42})
    for col, rx in enumerate([s.mono, s.bi]):
        x, _ = sigmf(os.path.join(s.out, f"{rx}_rx"))
        seg = np.asarray(x[k0 * npri:(k0 + 1) * npri], dtype=np.complex128)
        t_us = np.arange(npri) / fs * 1e6
        paths = s.paths_into(rx)
        pw = [float(s.power(l, k, t0)) for l, k in paths]
        # Row 1: I/Q as written to the receiver's SigMF file (sqrt(W)), shown as volts into 50 ohm
        a = ax[0, col]
        a.plot(t_us, seg.real * np.sqrt(50) * 1e6, lw=.6, label="I")
        a.plot(t_us, seg.imag * np.sqrt(50) * 1e6, lw=.6, label="Q")
        if rx == s.bi:
            a.set_yscale("symlog", linthresh=10)
        a.set_ylabel("I/Q [µV into 50 Ω]")
        a.set_xlabel("time within PRI [µs]")
        a.set_title(f"{s.rx_title(rx)}\nreceived I/Q, one PRI at t = {t0:.4f} s ({rx}_rx.sigmf-data)", fontsize=10)
        # Row 2: instantaneous power, as received and noise-free
        a = ax[1, col]
        a.plot(t_us, 10 * np.log10(np.abs(seg) ** 2 + 1e-30) + 30, color="0.6", lw=.5, label="received (with noise)")
        if s.clean_out and os.path.exists(os.path.join(s.clean_out, f"{rx}_rx.sigmf-data")):
            xc, _ = sigmf(os.path.join(s.clean_out, f"{rx}_rx"))
            segc = np.asarray(xc[k0 * npri:(k0 + 1) * npri], dtype=np.complex128)
            a.plot(t_us, 10 * np.log10(np.abs(segc) ** 2 + 1e-30) + 30, color="C3", lw=1,
                   label="noise-free (same scenario, noise off)")
        a.axhline(s.noise_dbm(rx), color="k", ls="--", lw=1, label="noise floor kT·F·B")
        for i, ((link, kind), p) in enumerate(zip(paths, pw)):
            d = float(s.truth(link, kind, "distance_m", t0))
            a.axvspan(d / C * 1e6, d / C * 1e6 + len(pulse) / fs * 1e6, color=f"C{i}", alpha=.2)
            a.text(d / C * 1e6 + len(pulse) / fs * 1e6, p + 3, f" {'direct' if kind == 'direct' else 'echo'}: "
                   f"{p:.1f} dBm,\n arrives at {d / C * 1e6:.2f} µs", color=f"C{i}", fontsize=8, va="bottom",
                   bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=1))
        a.set_ylim(s.noise_dbm(rx) - 35, max([s.noise_dbm(rx)] + pw) + 18)
        a.set_ylabel("|x|² [dBm]"); a.set_xlabel("time within PRI [µs]  (shaded: logged arrival of each 10 µs pulse)")
        a.set_title("instantaneous received power", fontsize=10)
        for r in (0, 1):
            ax[r, col].grid(alpha=.3); ax[r, col].legend(fontsize=8, loc="upper right")
        # Row 3: matched filter, one pulse and one CPI filtered at the echo's logged Doppler
        a = ax[2, col]
        nfft, up = 512, 8  # matched filter, interpolated 8x in delay for display
        X = np.asarray(x[k0 * npri:(k0 + ncpi) * npri], dtype=np.complex128).reshape(ncpi, npri)
        P = np.fft.fft(X, nfft, axis=1) * np.conj(np.fft.fft(pulse, nfft))
        P = np.concatenate([P[:, :nfft // 2], np.zeros((ncpi, nfft * (up - 1)), complex), P[:, nfft // 2:]], axis=1)
        mf = np.fft.ifft(P, axis=1)[:, :npri * up] * up
        g = np.sum(np.abs(pulse) ** 2)
        path_m = np.arange(npri * up) / up / fs * C
        a.plot(path_m, 10 * np.log10(np.abs(mf[0]) ** 2 / g ** 2 + 1e-30) + 30, lw=.8, label="1 pulse")
        echo = paths[-1][0]
        fd = float(s.truth(echo, "echo_total", "doppler_hz", t0 + ncpi * pri / 2))
        w = np.hanning(ncpi)
        mfc = mf - mf.mean(axis=0, keepdims=True) if rx == s.bi else mf
        cpi = (w * np.exp(-2j * np.pi * fd * pri * np.arange(ncpi))) @ mfc
        a.plot(path_m, 10 * np.log10(np.abs(cpi) ** 2 / (g * w.sum()) ** 2 + 1e-30) + 30, lw=1,
               label=f"{ncpi}-pulse CPI at echo Doppler {fd:+.0f} Hz" + (", zero-Doppler canceller" if rx == s.bi else ""))
        for i, (link, kind) in enumerate(paths):
            a.axvline(float(s.truth(link, kind, "distance_m", t0)), color=f"C{i + 2}", ls="--", lw=1,
                      label=f"logged {'direct' if kind == 'direct' else 'echo'} path")
        a.set_xlim(0, 3000); a.set_ylim(s.noise_dbm(rx) - 45, max(pw) + 10)
        a.set_xlabel("path length [m]" + (" (range = path / 2)" if rx == s.mono else ""))
        a.set_ylabel("dBm (peak = path power)"); a.set_title("matched-filter (pulse-compressed) output", fontsize=10)
        a.grid(alpha=.3); a.legend(fontsize=8, loc="upper right")
    s.save(fig, f"03_received_iq_at_{s.mono}_and_{s.bi}.png")


def plot_distance_phase(s, t0=10.0, span=0.01):
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1], hspace=0.55, wspace=0.25)
    ax0 = fig.add_subplot(gs[0, :])
    for (link, kind), d in s.pd.groupby(["link", "kind"]):
        ax0.plot(d.time_s, d.distance_m, LINK_STYLE[kind], label=f"{link} [{kind}]")
    s.mark_legs(ax0)
    ax0.set_xlabel("time [s]"); ax0.set_ylabel("distance [m]"); ax0.grid(alpha=.3)
    ax0.legend(fontsize=7, ncol=2, loc="lower right")
    ax0.set_title(f"Distance per link, echo_total = R1 + R2 (top); distance-based phase -360*f*d/c per link, "
                  f"wrapped, {span*1e3:g} ms at t = {t0:g} s (bottom)", fontsize=10)
    panels = [(s.direct_link, "direct", f"direct: {s.tx}->{s.bi}"),
              (s.mono_link, "hop_tx_target", f"hop: {s.tx}->{s.tgt}"),
              (s.mono_link, "hop_target_rx", f"hop: {s.tgt}->{s.mono}"),
              (s.bi_link, "hop_target_rx", f"hop: {s.tgt}->{s.bi}"),
              (s.mono_link, "echo_total", f"echo at {s.mono} (monostatic)"),
              (s.bi_link, "echo_total", f"echo at {s.bi} (bistatic)")]
    for k, (link, kind, title) in enumerate(panels):
        a = fig.add_subplot(gs[1 + k // 3, k % 3])
        d = s.pd[(s.pd.link == link) & (s.pd.kind == kind)]
        w = d[(d.time_s >= t0) & (d.time_s <= t0 + span)]
        a.plot((w.time_s - t0) * 1e3, w.phase_deg, ".-", ms=3, lw=.7, color=f"C{k}")
        a.set_title(f"{title}\n(Doppler {w.doppler_hz.mean():+.0f} Hz)", fontsize=10)
        a.set_ylim(-195, 195); a.set_yticks([-180, -90, 0, 90, 180]); a.grid(alpha=.3)
        a.set_xlabel(f"time - {t0:g} s [ms]")
        if k % 3 == 0:
            a.set_ylabel("wrapped phase [deg]")
    s.save(fig, "04_distance_and_phase.png")


def plot_doppler(s):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for (link, kind), d in s.pd.groupby(["link", "kind"]):
        ax.plot(d.time_s, d.doppler_hz, LINK_STYLE[kind], lw=2.2 if kind == "echo_total" else 1, label=f"{link} [{kind}]")
    s.mark_legs(ax)
    ax.set_xlabel("time [s]"); ax.set_ylabel("Doppler [Hz]"); ax.grid(alpha=.3); ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"Doppler per link; echo_total = hop 1 + hop 2 (direct {s.direct_link} is static: 0 Hz)", pad=18)
    s.save(fig, "05_doppler_per_link.png")


def plot_antenna_pattern(s):
    if not s.pattern:
        return
    t = np.loadtxt(s.pattern, delimiter=",", comments="#")
    desc = [ln[2:].strip() for ln in open(s.pattern) if ln.startswith("#")][:3]
    fig = plt.figure(figsize=(12, 6.6))
    for k, (title, sel, ang) in enumerate([("azimuth cut (el = 0), E-plane", t[:, 1] == 0, 0),
                                           ("elevation cut (az = 0 and 180, 90 = zenith), H-plane", None, 1)]):
        a = fig.add_subplot(1, 2, k + 1, projection="polar")
        if sel is not None:
            c = t[sel]
            c = c[np.argsort(c[:, 0])]
            th, g = np.radians(c[:, 0]), c[:, 2]
        else:
            f = t[t[:, 0] == 0]
            b = t[t[:, 0] == -180]
            f, b = f[np.argsort(f[:, 1])], b[np.argsort(b[:, 1])]
            th = np.radians(np.concatenate([f[:, 1], 180 - b[::-1, 1]]))
            g = np.concatenate([f[:, 2], b[::-1, 2]])
        a.plot(np.append(th, th[0]), np.append(g, g[0]), lw=1.5)
        a.set_theta_zero_location("N"); a.set_theta_direction(-1 if k == 0 else 1)
        a.set_rlim(-30, 12); a.set_rticks([-20, -10, 0, 10])
        a.set_title(title + " [dBi]", fontsize=10, pad=22)
    fig.suptitle("\n".join(desc), fontsize=9, y=1.03)
    fig.subplots_adjust(wspace=0.35)
    s.save(fig, "11_antenna_pattern.png")


# ----------------------------------------------------------------------------- radar processing of the I/Q
class Processor:
    """CPI-by-CPI matched filter (4x range interpolation) and Doppler FFT."""

    def __init__(self, s, rx_name, cpi, max_lag, cancel_static, range_window=None, doppler_window="hann"):
        n_tx = s.nodes[s.tx]
        self.x, meta = sigmf(os.path.join(s.out, f"{rx_name}_rx"))
        wf, _ = sigmf(os.path.normpath(os.path.join(n_tx["_dir"], n_tx["tx"]["iq_file"])))
        self.fs, self.fc = meta["global"]["core:sample_rate"], n_tx["tx"]["frequency_hz"]
        on = np.abs(wf[:400000]) > 0
        self.npri = int(np.nonzero(on[1:] & ~on[:-1])[0][0] + 1)
        idx = np.nonzero(on[:self.npri])[0]
        self.pulse = np.asarray(wf[idx[0]:idx[-1] + 1], dtype=np.complex128)
        self.pri = self.npri / self.fs
        self.cpi, self.up, self.max_lag, self.cancel = cpi, 4, max_lag, cancel_static
        self.nfft = 1 << int(np.ceil(np.log2(self.npri + len(self.pulse))))
        P0 = np.fft.fft(self.pulse, self.nfft)
        self.H = np.conj(P0)
        self.range_window = range_window
        if range_window == "hamming":
            # range-sidelobe weighting in the frequency domain (mismatched filter): a Hamming window spanning the
            # swept band B only, centred on the chirp's own sweep, applied to the matched filter's frequency response
            inst = np.diff(np.unwrap(np.angle(self.pulse))) * self.fs / (2 * np.pi)
            self.band_hz = abs(np.polyfit(np.arange(len(inst)), inst, 1)[0]) * len(self.pulse)
            self.band_centre_hz = float(inst.mean())
            u = (np.fft.fftfreq(self.nfft, 1 / self.fs) - self.band_centre_hz) / self.band_hz
            self.Wf = np.where(np.abs(u) <= 0.5, 0.54 + 0.46 * np.cos(2 * np.pi * u), 0.0)
            self.H = self.H * self.Wf
        self.mf_peak = float(np.abs(np.sum(P0 * self.H)) / self.nfft)          # zero-lag output for the pulse itself
        self.filt_energy = float(np.sum(np.abs(self.H) ** 2) / self.nfft)       # sum |h|^2 (Parseval)
        self.range_lpg = self.mf_peak ** 2 / (np.sum(np.abs(self.pulse) ** 2) * self.filt_energy)
        self.win = np.hanning(cpi) if doppler_window == "hann" else np.ones(cpi)
        self.ndop = 4 * cpi
        self.lags = np.arange(max_lag * self.up) / self.up
        self.fd = np.fft.fftshift(np.fft.fftfreq(self.ndop, d=self.pri))
        self.gain = self.mf_peak * np.sum(self.win)
        self.ncpi = len(self.x) // (cpi * self.npri)

    def matched_filter(self, X):
        P = np.fft.fft(X, self.nfft, axis=1) * self.H
        h = self.nfft // 2
        Pz = np.concatenate([P[:, :h], np.zeros((X.shape[0], self.nfft * (self.up - 1)), complex), P[:, h:]], axis=1)
        return np.fft.ifft(Pz, axis=1)[:, :self.max_lag * self.up] * self.up

    def mf_at(self, X, lags):
        """Matched-filter output of each row of X at an exact (fractional) delay in samples."""
        k = np.fft.fftfreq(self.nfft) * self.nfft
        P = np.fft.fft(X, self.nfft, axis=1) * self.H
        lags = np.broadcast_to(np.asarray(lags, float), (X.shape[0],))
        return (P * np.exp(2j * np.pi * np.outer(lags, k) / self.nfft)).sum(axis=1) / self.nfft

    def rd(self, c):
        X = np.asarray(self.x[c * self.cpi * self.npri:(c + 1) * self.cpi * self.npri], dtype=np.complex128)
        mf = self.matched_filter(X.reshape(self.cpi, self.npri))
        if self.cancel:
            mf = mf - mf.mean(axis=0, keepdims=True)  # zero-Doppler canceller (removes the direct path)
        return np.fft.fftshift(np.fft.fft(mf * self.win[:, None], self.ndop, axis=0), axes=0)

    def run(self, lag_min, snap_cpis):
        rti = np.zeros((self.ncpi, len(self.lags)), np.float32)
        dti = np.zeros((self.ncpi, self.ndop), np.float32)
        pk = np.zeros((self.ncpi, 3))
        snaps = {}
        i0 = int(lag_min * self.up)

        def refine(a, b, c_):  # 3-point parabolic peak offset in bins
            den = a - 2 * b + c_
            return 0.5 * (a - c_) / den if den != 0 else 0.0

        for c in range(self.ncpi):
            R = np.abs(self.rd(c)) ** 2
            L = 10 * np.log10(R + 1e-40)
            rti[c] = L.max(axis=0)
            dti[c] = L[:, i0:].max(axis=1)
            d, r = np.unravel_index(np.argmax(R[:, i0:]), R[:, i0:].shape)
            r += i0
            dr = refine(L[d, r - 1], L[d, r], L[d, r + 1]) if 0 < r < L.shape[1] - 1 else 0.0
            dd = refine(L[d - 1, r], L[d, r], L[d + 1, r]) if 0 < d < L.shape[0] - 1 else 0.0
            pk[c] = (self.lags[r] + dr / self.up, self.fd[d] + dd * (self.fd[1] - self.fd[0]), R[d, r])
            if c in snap_cpis:
                snaps[c] = L
        return (np.arange(self.ncpi) + 0.5) * self.cpi * self.pri, rti, dti, pk, snaps


def iq_radar_plots(s, cpi):
    out = {}
    direct_m = s.pd[(s.pd.link == s.direct_link) & (s.pd.kind == "direct")].distance_m.iloc[0]
    for rx, link, cancel in [(s.mono, s.mono_link, False), (s.bi, s.bi_link, True)]:
        p = Processor(s, rx, cpi, 48, cancel)
        # search starts just before the shortest possible echo path (bistatic: the direct-path baseline)
        lag_min = 0 if rx == s.mono else max(1, int(direct_m / C * p.fs) - 1)
        # snapshots spread over the run, where the echo is clear of the zero-Doppler canceller notch
        tc = (np.arange(p.ncpi) + 0.5) * cpi * p.pri
        good = tc[np.abs(s.truth(link, "echo_total", "doppler_hz", tc)) > 4 / (cpi * p.pri)] if cancel else tc
        if len(good) < 3:  # echo never clears the canceller notch: just spread snapshots over the run
            good = tc
        snap_c = [int(np.quantile(good, q) / (cpi * p.pri)) for q in (0.1, 0.5, 0.9)]
        print(f"processing {rx}: {p.ncpi} CPIs of {cpi} pulses")
        out[rx] = (p, link) + p.run(lag_min, snap_c) + (snap_c,)

    for rx, fname in [(s.mono, f"06_{s.mono}_monostatic_rti_dti.png"), (s.bi, f"07_{s.bi}_bistatic_rti_dti.png")]:
        p, link, t, rti, dti, pk, snaps, snap_c = out[rx]
        mono = rx == s.mono
        y = p.lags / p.fs * C / (2 if mono else 1)
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        rti = rti - rti.max(axis=1, keepdims=True)  # normalise each block: echo power spans > 50 dB
        dti = dti - dti.max(axis=1, keepdims=True)
        im = ax[0].imshow(rti.T, origin="lower", aspect="auto", extent=[t[0], t[-1], y[0], y[-1]],
                          vmin=-40, vmax=0, cmap="viridis")
        tr = s.truth(link, "echo_total", "distance_m", t)
        ax[0].plot(t, tr / 2 if mono else tr, "r--", lw=.8, label="logged (truth)")
        ax[0].set_ylabel("range [m]" if mono else "bistatic path R1+R2 [m]")
        ax[0].set_ylim(0, 1000 if mono else 2000)
        fig.colorbar(im, ax=ax[0], label="dB re block max")
        im = ax[1].imshow(dti.T, origin="lower", aspect="auto", extent=[t[0], t[-1], p.fd[0], p.fd[-1]],
                          vmin=-40, vmax=0, cmap="viridis")
        ax[1].plot(t, s.truth(link, "echo_total", "doppler_hz", t), "r--", lw=.8, label="logged (truth)")
        ax[1].set_ylim(-1000, 1000); ax[1].set_ylabel("Doppler [Hz]")
        if not mono:
            ax[1].text(0.02, 0.04, "zero-Doppler canceller removes the direct path, and with it the echo\n"
                       "while the echo's bistatic Doppler is within ~1 bin of 0", transform=ax[1].transAxes,
                       fontsize=8, color="w")
        fig.colorbar(im, ax=ax[1], label="dB re block max")
        for a, nm in zip(ax, ["range-time intensity", "Doppler-time intensity"]):
            a.set_xlabel("time [s]"); a.legend(loc="upper right"); a.set_title(f"{s.rx_title(rx)}\n{nm}", fontsize=10)
        s.save(fig, fname)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), gridspec_kw={"hspace": 0.35, "wspace": 0.3})
    for row, rx in enumerate([s.mono, s.bi]):
        p, link, t, rti, dti, pk, snaps, snap_c = out[rx]
        mono = rx == s.mono
        y = p.lags / p.fs * C / (2 if mono else 1)
        for col, c in enumerate(snap_c):
            R, a = snaps[c], ax[row, col]
            a.imshow(R, origin="lower", aspect="auto", extent=[y[0], y[-1], p.fd[0], p.fd[-1]],
                     vmin=R.max() - 50, vmax=R.max(), cmap="viridis")
            tc = (c + 0.5) * cpi * p.pri
            a.plot(s.truth(link, "echo_total", "distance_m", tc) / (2 if mono else 1),
                   s.truth(link, "echo_total", "doppler_hz", tc), "o", mfc="none", mec="r", ms=18, mew=1.2)
            a.set_ylim(-1000, 1000); a.set_xlim(0, 1000 if mono else 2000)
            a.set_title(f"{rx} {'monostatic' if mono else 'bistatic'}, t = {tc:.2f} s (o = logged)", fontsize=10)
            a.set_xlabel("range [m]" if mono else "bistatic path [m]"); a.set_ylabel("Doppler [Hz]")
    s.save(fig, "08_range_doppler_snapshots.png")

    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for rx, col in [(s.mono, "C0"), (s.bi, "C1")]:
        p, link, t, rti, dti, pk, snaps, snap_c = out[rx]
        tr_path = s.truth(link, "echo_total", "distance_m", t)
        tr_fd = s.truth(link, "echo_total", "doppler_hz", t)
        tr_pw = s.power(link, "echo_total", t)
        meas_path, meas_pw = pk[:, 0] / p.fs * C, 10 * np.log10(pk[:, 2] / p.gain ** 2) + 30
        ok = np.abs(tr_fd) > 2 / (cpi * p.pri) if rx == s.bi else np.ones_like(t, bool)
        snr_exp = tr_pw + 10 * np.log10(p.gain ** 2 / (p.filt_energy * np.sum(p.win ** 2))) - s.noise_dbm(rx)
        ok &= snr_exp >= 18.0  # expected post-processing SNR; weaker blocks can lose to the largest of ~25k noise cells
        T = cpi * p.pri  # blocks that straddle a velocity change (leg boundary) have no single Doppler
        for a_, b_, lab_ in s.legs[1:]:
            ok &= ~((t - T / 2 < a_) & (t + T / 2 > a_))
        lab = f"at {rx}: {link}"
        ax[0].plot(t[ok], meas_path[ok] - tr_path[ok], ".", ms=2, color=col, label=lab)
        ax[1].plot(t[ok], pk[ok, 1] - tr_fd[ok], ".", ms=2, color=col, label=lab)
        ax[2].plot(t, tr_pw, "-", color=col, lw=1.5, label=f"{lab} logged")
        ax[2].plot(t[ok], meas_pw[ok], ".", ms=2, color=col, alpha=.6, label=f"{lab} measured from I/Q")
        e_r, e_f, e_p = meas_path[ok] - tr_path[ok], pk[ok, 1] - tr_fd[ok], meas_pw[ok] - tr_pw[ok]
        if not ok.any():
            print(f"{link}: no blocks with the echo outside the zero-Doppler notch (no statistics)")
            continue
        print(f"{link}: {ok.sum()} of {len(ok)} blocks (SNR >= 18 dB, outside notch/turns): path error {np.mean(e_r):+.2f} +/- {np.std(e_r):.2f} m, Doppler error "
              f"{np.mean(e_f):+.2f} +/- {np.std(e_f):.2f} Hz, power error {np.median(e_p):+.2f} dB (median)")
    p = out[s.mono][0]
    ax[0].set_ylabel("path error [m]")
    ax[0].set_title(f"I/Q-measured minus logged (parabolic peak interpolation; raw bin {C / p.fs:.1f} m path)", pad=16)
    ax[0].text(0.5, 0.04, f"blocks with expected SNR >= 18 dB; {s.bi} also only where its echo Doppler is > 2 bins from 0",
               transform=ax[0].transAxes, ha="center", fontsize=8)
    ax[1].set_ylabel("Doppler error [Hz]")
    ax[1].set_title(f"Doppler (raw bin {1 / (cpi * p.pri):.1f} Hz; CPI {cpi} pulses)")
    ax[2].set_ylabel("echo power [dBm]"); ax[2].set_title("Echo power: logged vs measured from the receiver I/Q")
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8, markerscale=4, loc="lower right"); s.mark_legs(a, text=(a is ax[0]))
    ax[1].text(0.01, 0.04, "blocks straddling a leg change (instant velocity step) are excluded",
               transform=ax[1].transAxes, fontsize=8)
    s.save(fig, "09_iq_vs_logged_validation.png")

    # Pulse-by-pulse carrier phase of the monostatic echo vs the logged distance-based phase
    p, link = out[s.mono][0], s.mono_link
    t_start, npulse = 10.0, 300
    p0 = int(t_start / p.pri)
    X = np.asarray(p.x[p0 * p.npri:(p0 + npulse) * p.npri], dtype=np.complex128).reshape(npulse, p.npri)
    tp = (p0 + np.arange(npulse)) * p.pri
    t_mid = tp + s.truth(link, "echo_total", "distance_m", tp) / C + len(p.pulse) / p.fs / 2  # pulse centre
    meas = p.mf_at(X, s.truth(link, "echo_total", "distance_m", t_mid) / C * p.fs)  # exact delay
    logged = wrap_deg(-360.0 * p.fc * s.truth(link, "echo_total", "distance_m", t_mid) / C)
    meas_deg = np.degrees(np.angle(meas))
    err = wrap_deg(meas_deg - logged)
    pw = 10 ** ((s.power(link, "echo_total", tp.mean()) - 30) / 10)
    snr = pw * len(p.pulse) / 10 ** ((s.noise_dbm(s.mono) - 30) / 10)  # per pulse after matched filter
    std_exp = np.degrees(1 / np.sqrt(2 * snr))
    pb = out[s.bi][0]
    dl = s.pd[(s.pd.link == s.direct_link) & (s.pd.kind == "direct")]
    Xb = np.asarray(pb.x[10 * pb.npri:110 * pb.npri], dtype=np.complex128).reshape(100, pb.npri)
    ph_d = np.degrees(np.angle(pb.mf_at(Xb, dl.distance_m.iloc[0] / C * pb.fs).mean()))
    print(f"direct path phase: measured {ph_d:+.3f} deg, logged {dl.phase_deg.iloc[0]:+.3f} deg")
    print(f"echo phase error: mean {np.mean(err):+.3f} deg, std {np.std(err):.2f} deg")
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot((tp - t_start) * 1e3, logged, "-", lw=1, label="logged: -360*f*(R1+R2)/c")
    ax[0].plot((tp - t_start) * 1e3, meas_deg, ".", ms=4, label=f"measured at {s.mono}: matched-filter peak phase per pulse")
    ax[0].set_ylabel("phase [deg]"); ax[0].set_yticks([-180, -90, 0, 90, 180]); ax[0].legend(loc="upper right")
    ax[0].set_title(f"Echo carrier phase, {link}, from t = {t_start} s ({npulse} pulses)")
    ax[1].plot((tp - t_start) * 1e3, err, ".", ms=4)
    ax[1].set_ylabel("measured - logged [deg]"); ax[1].set_xlabel("time [ms]"); ax[1].grid(alpha=.3)
    ax[1].set_title(f"Echo phase error: mean {np.mean(err):+.2f} deg, std {np.std(err):.1f} deg "
                    f"(thermal-noise expectation {std_exp:.1f} deg at {10*np.log10(snr):.1f} dB per-pulse SNR)\n"
                    f"Direct path {s.direct_link} at {s.bi}: measured {ph_d:+.3f} deg, "
                    f"logged {dl.phase_deg.iloc[0]:+.3f} deg", fontsize=10)
    s.save(fig, "10_phase_validation.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--noiseless", help="config of a noise-free companion run (for the received-I/Q figure)")
    ap.add_argument("--cpi", type=int, default=128)
    a = ap.parse_args()
    s = Scenario(a.config, a.noiseless)
    print(f"roles: tx {s.tx}, monostatic rx {s.mono}, bistatic rx {s.bi}, target {s.tgt}; legs {s.legs}")
    plot_geometry(s)
    plot_path_loss_at_receivers(s)
    plot_received_iq(s)
    plot_distance_phase(s)
    plot_doppler(s)
    plot_antenna_pattern(s)
    iq_radar_plots(s, a.cpi)
