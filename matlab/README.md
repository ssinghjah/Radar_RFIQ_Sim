# MATLAB scripts (echo_twin)

Run from this folder in MATLAB; each script saves a `.fig` with `savefig` (in Octave it prints a `.png` instead).

| Script | Figure | Content |
|---|---|---|
| `lfm_waveform.m` | `lfm_waveform.fig` | LW1's LFM waveform: one pulse (I/Q), instantaneous frequency, pulse train, matched-filter output. Reads `../scenario/waveforms/lfm_3p2MHz.sigmf-data` if present, otherwise synthesises the chirp. |
| `phasors_LW2.m` | `phasors_LW2.fig` | Phasors at t = 27.3 s (UAV midway, 10 m/s): transmitted at LW1, free-space links (LW1–LW2, LW1–UAV, UAV–LW2), received at LW2 after the antenna gains (direct, echo, net). Antennas face each other, tilted up 65°. Values embedded from the engine logs. |
| `scenario_plot.m` | `scenario.fig` | LW1, LW2 and the UAV trajectory (top view) plus altitude and speed vs time. Reads `uav_trajectory.csv`. |

