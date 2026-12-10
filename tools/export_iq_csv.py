#!/usr/bin/env python3
"""Export the I/Q of one pulse interval starting at t to CSV, per case (tx, direct, echo, combined,
recorded). Needs the main run, the noise-free run and the noise-free direct-only run (no drone).
  python3 tools/export_iq_csv.py --t 16.772"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import plot_results as P  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--t", type=float, required=True)
ap.add_argument("--config", default="scenario/global.json"); a = ap.parse_args()
S = P.Scenario(a.config); fs, npri, t = 4e6, 400, a.t
n0 = int(round(t * fs)); idx = np.arange(n0, n0 + npri)
wf, _ = P.sigmf("scenario/waveforms/lfm_3p2MHz")
get = lambda b: np.asarray(P.sigmf(b)[0][idx], np.complex128)
pt = np.sqrt(10 ** ((S.nodes[S.tx]["tx"]["power_dbm"] - 30) / 10))
full, dironly = get("out_noiseless/LW2_rx"), get("out_noiseless_direct/LW2_rx")
cases = {"tx_LW1": pt * np.asarray(wf[idx % len(wf)], np.complex128), "rx_LW2_direct": dironly,
         "rx_LW2_echo": full - dironly, "rx_LW2_combined": full, "rx_LW2_recorded": get("out/LW2_rx"),
         "rx_LW1_echo": get("out_noiseless/LW1_rx"), "rx_LW1_recorded": get("out/LW1_rx")}
d = f"out/iq_csv_t{t:g}"; os.makedirs(d, exist_ok=True)
cols = [idx, idx / fs, (idx - n0) / fs * 1e6]; fmt = ["%d", "%.9f", "%.2f"]
for k, x in cases.items():
    np.savetxt(f"{d}/{k}.csv", np.column_stack(cols + [x.real, x.imag]), delimiter=",", comments="",
               header="sample_index,time_s,time_after_t_us,I_sqrtW,Q_sqrtW", fmt=fmt + ["%.9e"] * 2)
np.savetxt(f"{d}/all_cases.csv", np.column_stack(cols + [v for x in cases.values() for v in (x.real, x.imag)]),
           delimiter=",", comments="", fmt=fmt + ["%.9e"] * (2 * len(cases)),
           header="sample_index,time_s,time_after_t_us," + ",".join(f"{k}_I,{k}_Q" for k in cases))
tl = S.pl.time_s.iloc[(S.pl.time_s - t).abs().argmin()]; pl, pdf = S.pl[S.pl.time_s == tl], S.pd[S.pd.time_s == tl]
row = lambda df, l, k: df[(df.link == l) & (df.kind == k)].iloc[0]
ph = lambda dbm, deg: np.sqrt(10 ** ((dbm - 30) / 10)) * np.exp(1j * np.radians(deg))
dp = ph(row(pl, S.direct_link, "direct").rx_power_dbm, row(pdf, S.direct_link, "direct").phase_deg)
ep = ph(row(pl, S.bi_link, "echo_total").rx_power_dbm, row(pdf, S.bi_link, "echo_total").phase_deg)
with open(f"{d}/phasors_LW2.csv", "w") as f:
    f.write("phasor,I_sqrtW,Q_sqrtW,magnitude_sqrtW,power_dbm,phase_deg\n")
    for n, z in (("transmitted_LW1", pt + 0j), ("direct", dp), ("echo", ep), ("combined", dp + ep)):
        f.write(f"{n},{z.real:.9e},{z.imag:.9e},{abs(z):.9e},{10*np.log10(abs(z)**2)+30:.4f},{np.degrees(np.angle(z)):.4f}\n")
print("wrote", d)
