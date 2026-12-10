echo_twin I/Q excerpt, 16-bit
Scenario: LW1 transmits and receives (monostatic), LW2 receives only (bistatic). UAV flies LW1 -> LW2 at 50 m, 10 m/s.
Antennas: 5-element Yagi, NBS TN 688 Fig. 15 measured pattern, boresights facing each other, tilted up 60.5 deg.
Files: LW1_rx / LW2_rx: SigMF ci16_le = interleaved int16 I, Q (little-endian), 3,993,600 samples = 0.9984 s at 4 MS/s,
       starting 26.803200 s into the flight (sample 107,212,800 of the full recording); 78 CPIs of 128 pulses x 400 samples.
       Both receivers share one scale (like one ADC gain): scale = echo_twin:sqrt_watt_per_lsb in the .sigmf-meta,
       full scale -68.7 dBm per rail with 3 dB headroom over the strongest sample (LW2 direct path); no clipping.
       Power: P[W] = (I^2 + Q^2) * scale^2.  Thermal noise is about 450 LSB rms per rail; quantization noise is 64 dB below it.
       tx_pulse_one_pri: one pulse interval of the transmit waveform (40-sample chirp + 360 zeros), normalized amplitude.
Waveform: LFM, 3.2 MHz sweep, 10 us pulse (40 samples), PRI 100 us (400 samples), carrier 3.5 GHz, Pt 4 W peak.
Read in Python:  v = np.fromfile('LW1_rx.sigmf-data', '<i2').astype(float); x = (v[0::2] + 1j*v[1::2]).reshape(-1, 400)
Read in MATLAB:  f = fopen('LW1_rx.sigmf-data'); v = fread(f, [2 Inf], 'int16=>double'); fclose(f); x = complex(v(1,:), v(2,:));
