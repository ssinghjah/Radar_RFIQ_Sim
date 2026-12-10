# echo_twin: standalone radar digital twin (Section 1.2, independent of AERPAW)

A main controller loops over time steps and hands a channel engine everything needed to compute every receiver's I/Q at that step: node locations, direct links, echo links, RCS profiles, and the I/Q each transmitter sent. The engine passes the samples through each link (direct tx→rx, and for each echo the tx→target and target→rx hops), sums all paths coherently per receiver, adds thermal noise and writes the receiver's SigMF recording. No external dependencies (C++17).

```
global.json ──► Controller (src/main.cpp)
node/*.json        │  loads configs, QGC trajectories, RCS files, SigMF tx recordings
                   │  builds direct links (tx→rx) and echo links (tx→rcs→rx, incl. monostatic)
                   │  for each step [t0, t1): node states at t0 and t1 + tx I/Q for the step
                   ▼
            ChannelEngine::ProcessStep (src/ChannelEngine.cpp)
                   │  per link: path loss, distance-based phase, Doppler
                   │  per receiver: coherent sum of all paths + kT·F·B noise
                   ▼
            <rx>_rx.sigmf-data/.sigmf-meta, path_loss.csv, phase_doppler.csv, trajectories.csv
```

## Build, run, plot

```bash
make                                    # or cmake -B build && cmake --build build
./build/et_wavegen lfm --fs 4e6 --fc 3.5e9 --bw 3.2e6 --pw 10e-6 --pri 100e-6 --n 1000 \
                   -o scenario/waveforms/lfm_3p2MHz
./build/echo_twin scenario/global.json
./build/echo_twin scenario/global_noiseless.json   # optional: same scenario, noise off (clean I/Q reference)
python3 tools/plot_results.py --config scenario/global.json --noiseless scenario/global_noiseless.json
```

## Using real tower positions (e.g. AERPAW LW1/LW2)

```bash
python3 tools/make_scenario.py --lw1 LAT LON ANT_ALT_MSL --lw2 LAT LON ANT_ALT_MSL [--ground-msl M] [--side left|right]
./build/echo_twin scenario/global.json
./build/echo_twin scenario/global_noiseless.json
python3 tools/plot_results.py --config scenario/global.json --noiseless scenario/global_noiseless.json
```

`make_scenario.py` rewrites the three `.waypoints` files, sets the ENU origin to LW1 and the run duration, and re-places the drone mission with the same shape relative to the actual LW1→LW2 baseline (`--side` picks which side of the line it flies on, e.g. to stay inside the geofence).

## Inputs

**Global config** (`scenario/global.json`): `simulation` (duration, `step_s` number or `"auto"` with `target_step_s`, output dir, seed), `origin` (lat/lon/alt of the local ENU frame), `channel` (`path_loss_model`: `free_space` or `log_distance` with `path_loss_exponent`, `reference_distance_m`, `extra_loss_db`; `noise`, `noise_temperature_k`, `interp_taps`, `light_time_correction`, `max_path_delay_s`), `logging` (`path_loss`, `phase_doppler`, `trajectories`, `interval_s`; 0 = every step), and the list of node files. Relative paths are resolved against the file that contains them; `//` comments are allowed.

**Node config** (`scenario/nodes/*.json`): `name`, `id`, `type` (`radio` = non-RCS, `rcs` = radar target), `trajectory_file`, `rcs_file` (for `rcs`), optional `cruise_speed_mps`, `climb_rate_mps`, `start_time_s`, `yaw_deg`, and optional `tx` (`iq_file`, `frequency_hz`, `sample_rate_hz`, `power_dbm`, `loop`) and `rx` (`frequency_hz`, `sample_rate_hz`, `noise_figure_db`) blocks. Each block has its own antenna: either `antenna_gain_dbi` (isotropic) or `antenna_pattern_file` (CSV `az_deg, el_deg, gain_dbi`, az = 0 on boresight) with `antenna_bearing_deg` (boresight, clockwise from North) and `antenna_tilt_deg` (positive up).

**Antenna patterns**: `tools/make_yagi_pattern.py` writes a Yagi-Uda table from a physical model (half-wave dipole element × end-fire array factor). The default 6-element design gives 10.0 dBi, 59° (E-plane, azimuth) × 77° (H-plane, elevation) half-power beamwidth and 18.4 dB front-to-back, horizontal polarisation. A measured pattern can be dropped in using the same CSV format. Gains are evaluated toward the far end of each link every step (tx toward the target or receiver, rx toward the target or transmitter) and logged as `tx_gain_dbi` / `rx_gain_dbi` in `path_loss.csv`. Polarisation mismatch is not modelled.

**Trajectories**: QGroundControl waypoint files (`QGC WPL 110`, what QGC writes with *Save to File*). Supported items: NAV_WAYPOINT (16, hold time), NAV_LOITER_TIME (19), NAV_RETURN_TO_LAUNCH (20), NAV_LAND (21), NAV_TAKEOFF (22) and DO_CHANGE_SPEED (178). A file with only the home line is a fixed node. Turns are instantaneous, so Doppler steps at waypoints.

**Transmit I/Q**: SigMF recordings (`cf32_le`, `ci16_le`, `ci8`); the recording's sample rate must match the node's `tx.sample_rate_hz`. Receivers are written as SigMF `cf32_le` in √W at the antenna port.

**RCS file**: CSV rows `az_deg, el_deg, rcs_dbsm`. One row is a constant RCS (sphere); a regular az/el grid is interpolated in dB. The aspect is the direction from the target toward the radar in the target body frame (nose along the horizontal velocity); bistatic links use the bisector of the incident and scattered directions.

## Per-link model

| Link | Path loss | Phase | Doppler |
|---|---|---|---|
| direct tx→rx | PL(R) | −360°·fR/c | −(f/c)·dR/dt |
| hop tx→target | PL(R₁) | −360°·fR₁/c | −(f/c)·dR₁/dt |
| hop target→rx | PL(R₂) | −360°·fR₂/c | −(f/c)·dR₂/dt |
| echo total | PL₁ + PL₂ − 10log₁₀(4πσ/λ²) | sum of hops | sum of hops |

Each path adds √(PₜGₜGᵣ)·10^(−L/20)·s(t − τ)·e^{jφ} to the receiver, with τ = path length / c and a band-limited fractional-delay read of the transmitted samples (which also resamples when tx/rx rates differ, and applies the tx/rx carrier offset). With free space the echo row reduces exactly to the bistatic radar equation. The two hops of an echo are cascaded analytically (one read at τ₁ + τ₂, phase φ₁ + φ₂) rather than resampling the signal twice.

**Step and sample timing.** With `"step_s": "auto"` the step is the multiple of 1/gcd(all sample rates) closest to `target_step_s`, so every step holds a whole number of samples at every rate and every sample is consumed at its own sampling instant. Distances are evaluated at the step boundaries (with light-time correction) and interpolated per sample, so delay and carrier phase advance sample by sample, Doppler is constant within a step, and phase is continuous across steps. The engine renders each step one step later (the interpolator reads a few samples ahead); timestamps in the output are exact and `Flush()` renders the final step.

## Logs

`path_loss.csv`: `time_s, link, kind, tx, target, rx, distance_m, path_loss_db, rcs_dbsm, rx_power_dbm`, with `kind` ∈ {direct, hop_tx_target, hop_target_rx, echo_total}.
`phase_doppler.csv`: `time_s, link, kind, tx, target, rx, distance_m, phase_deg, doppler_hz` for the same kinds (phase = −360·f·d/c, wrapped to ±180°); `direct` and `echo_total` rows are the Doppler between a radio pair.

## Example scenario and validation

LW1 is the monostatic radar: it transmits (3.5 GHz, 4 W, 4 MS/s LFM pulses: 3.2 MHz, 10 µs, PRI 100 µs) and receives its own echo; LW2 is a receive-only bistatic node. Positions are the AERPAW Lake Wheeler towers LW1 at 35.727484, −78.695912 and LW2 at 35.728211, −78.700923 (460 m apart, bearing 280°), antennas assumed 20 m above flat ground at 125 m MSL; the current configuration uses 0 dBi omnidirectional antennas (the 6-element Yagi pattern in `scenario/antennas/yagi6.csv` can be re-enabled per node). A drone (angle-dependent RCS ≈ −13 to −6 dBsm) flies a QGC mission generated with `tools/make_scenario.py ... --side left` on the south side of the LW1–LW2 line: climb to 40 m (0–5 s), fly north toward the LW1–LW2 line at 20 m/s, then west parallel to it (ends at 24.2 s). Links: direct LW1→LW2, echo LW1→drone→LW1 (monostatic), echo LW1→drone→LW2 (bistatic). `tools/snapshot.py --t T` prints the UAV position and per-link distance, path loss, phase and Doppler at any instant and plots the received I/Q.

`tools/plot_results.py` processes the receiver I/Q independently (matched filter + 128-pulse Doppler FFT) and compares it with the logs:

| Check | Monostatic | Bistatic |
|---|---|---|
| Path length, I/Q minus logged | +0.05 ± 1.75 m | −0.24 ± 1.92 m |
| Doppler, I/Q minus logged | +0.03 ± 1.82 Hz | +0.08 ± 1.90 Hz |
| Echo power, I/Q minus logged (median) | −0.09 dB | −0.11 dB |
| Echo carrier phase per pulse | +0.30° mean, 9.8° std (thermal-noise limited) | |
| Direct-path phase | | 60.074° measured vs 60.044° logged |

Plots are written to `<output_dir>/plots/`: 01 geometry with GPS, 02 path loss and received power per path at LW1 and LW2, 03 received I/Q at LW1 and LW2 (raw I/Q, instantaneous power with and without noise, matched-filter output), 04 distance and phase per link, 05 Doppler per link, 06/07 range- and Doppler-time maps at LW1/LW2, 08 range-Doppler snapshots, 09 I/Q vs logged errors, 10 phase validation.

## Limitations

Antenna patterns are fixed to the node (no attitude for airborne antennas) and polarisation is ignored; free-space or log-distance loss only (no ground reflection or clutter); no tx→rx leakage for monostatic nodes; instantaneous turns between waypoints; the RCS table uses a single (bisector) aspect for bistatic links.

## Null steering of the tower antennas (direct-path suppression)

`tools/null_steering.py` finds the nulls of the antenna's azimuth cut (Yagi-6: ±63.75°, ±95°, ±147.5° from
boresight), points one null of each tower's antenna at the other tower, and maps the post-processing SNR of
the monostatic (LW1) and bistatic (LW2) echo for a UAV at a given height (`--h`, default 50 m; `--rcs`,
default 0.073 m²); `tools/plot_null_steering.py` draws the maps. The current configuration uses the best
combination: Yagi-6 at LW1 (Tx and Rx) with boresight 343.84° and at LW2 (Rx) with boresight 36.34°, so
the ±63.75° first nulls face each other along the baseline and both main lobes look inward over the area
north of it. This lowers the direct path at LW2 from −60.6 dBm (omni) to −117.1 dBm, 14 dB below the noise
floor. The narrow first null needs ±2° pointing accuracy; the broad ±95° null tolerates ±7° but turns the
main lobes perpendicular to the baseline. The drone RCS is a constant 0.073 m² (−11.37 dBsm), and the test
mission climbs to 50 m at the take-off point and flies 501 m NW at 10 m/s through both main lobes.
