#!/usr/bin/env python3
"""Markdown table comparing the isotropic sweep with the 4-element Yagi at its best tilt.

  python3 tools/sweep_table_iso.py out/results/sweep_isotropic.csv out/results/sweep_yagi4_t80.csv
"""
import sys
import pandas as pd

pm = lambda m, s, d: "—" if pd.isna(m) else f"{m:+.{d}f} ± {s:.{d}f}".replace("-", "−")
rows = []
for path, name in zip(sys.argv[1:], ["Isotropic", "4-el Yagi, 80.75°"]):
    df = pd.read_csv(path)
    df["antenna"] = name
    rows.append(df)
df = pd.concat(rows).sort_values(["alt_m", "antenna"])
print("| Altitude | Antenna | Direct at LW2 | LW1 detected | LW1 range error (m) | LW1 Doppler error (Hz) "
      "| LW2 detected, no canceller | LW2 detected, canceller | LW2 path error (m), best case | LW2 Doppler error (Hz), best case |")
print("|---|---|---|---|---|---|---|---|---|---|")
for _, r in df.iterrows():
    c = "lw2c" if r.get("lw2c_detected_pct", 0) >= r.lw2_detected_pct else "lw2"      # errors from the better LW2 case
    print(f"| {r.alt_m:.0f} m | {r.antenna} | " + f"{r.direct_dbm:.1f} dBm".replace("-", "−")
          + f" | {r.lw1_detected_pct:.0f}% | {pm(r.lw1_range_err_mean, r.lw1_range_err_std, 2)} | {pm(r.lw1_dop_err_mean, r.lw1_dop_err_std, 2)}"
          + f" | {r.lw2_detected_pct:.0f}% | {r.lw2c_detected_pct:.0f}%"
          + f" | {pm(r[c + '_range_err_mean'], r[c + '_range_err_std'], 2)} | {pm(r[c + '_dop_err_mean'], r[c + '_dop_err_std'], 2)} |")
