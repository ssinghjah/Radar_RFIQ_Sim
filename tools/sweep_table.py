#!/usr/bin/env python3
"""Print a sweep_tilt_alt.py result CSV as a Markdown table.  python3 tools/sweep_table.py out/results/sweep_yagi4.csv"""
import sys
import pandas as pd

df = pd.read_csv(sys.argv[1]).sort_values(["alt_m", "tilt_deg"])
pm = lambda m, s, d: "—" if pd.isna(m) else f"{m:+.{d}f} ± {s:.{d}f}".replace("-", "−")
print("| Altitude | Tilt | Direct at LW2 | LW1 detected | LW1 range error (m) | LW1 Doppler error (Hz) | LW2 detected | LW2 path error (m) | LW2 Doppler error (Hz) |")
print("|---|---|---|---|---|---|---|---|---|")
for _, r in df.iterrows():
    print(f"| {r.alt_m:.0f} m | {r.tilt_deg:g}° | {r.direct_dbm:.1f} dBm".replace("-", "−")
          + f" | {r.lw1_detected_pct:.0f}% | {pm(r.lw1_range_err_mean, r.lw1_range_err_std, 2)} | {pm(r.lw1_dop_err_mean, r.lw1_dop_err_std, 2)}"
          + f" | {r.lw2_detected_pct:.0f}% | {pm(r.lw2_range_err_mean, r.lw2_range_err_std, 2)} | {pm(r.lw2_dop_err_mean, r.lw2_dop_err_std, 2)} |")
