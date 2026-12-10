#!/usr/bin/env python3
"""Convert echo_twin SigMF recordings (cf32_le, sample values in sqrt(W)) to 16-bit integer I/Q (ci16_le).

All files given together share one scale, like one ADC gain setting: full scale is the largest |I| or |Q| over the
files plus --headroom-db, unless --full-scale-dbm fixes it (then samples beyond it clip, and the clip count is
reported). The scale is stored in the metadata so power can be recovered:  P[W] = |I + jQ|^2 * scale^2.

  python3 tools/iq_to_ci16.py out/LW1_rx out/LW2_rx --out-dir out/ci16 [--headroom-db 3]
"""
import argparse, json, os
import numpy as np

FS = 32767


def peak_abs(x, chunk=1 << 24):
    m = 0.0
    for i in range(0, len(x), chunk):
        c = np.asarray(x[i:i + chunk])
        m = max(m, float(np.max(np.abs(c.real))), float(np.max(np.abs(c.imag))))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bases", nargs="+", help="SigMF base paths (without .sigmf-data)")
    ap.add_argument("--out-dir", required=True); ap.add_argument("--headroom-db", type=float, default=3.0)
    ap.add_argument("--full-scale-dbm", type=float, help="fix the per-rail full scale instead of fitting the data")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    xs = [np.memmap(b + ".sigmf-data", dtype=np.complex64, mode="r") for b in a.bases]
    if a.full_scale_dbm is not None:
        full = np.sqrt(10 ** ((a.full_scale_dbm - 30) / 10))
    else:
        full = max(peak_abs(x) for x in xs) * 10 ** (a.headroom_db / 20)
    scale = full / FS                                                     # sqrt(W) per LSB
    for b, x in zip(a.bases, xs):
        meta = json.load(open(b + ".sigmf-meta"))
        assert meta["global"]["core:datatype"] == "cf32_le"
        out = os.path.join(a.out_dir, os.path.basename(b))
        clips = 0
        with open(out + ".sigmf-data", "wb") as f:
            for i in range(0, len(x), 1 << 24):
                c = np.asarray(x[i:i + (1 << 24)])
                v = np.empty(2 * len(c), np.float64); v[0::2], v[1::2] = c.real / scale, c.imag / scale
                v = np.rint(v); clips += int(np.sum(np.abs(v) > FS))
                np.clip(v, -FS, FS, out=v); v.astype("<i2").tofile(f)
        g = meta["global"]
        g["core:datatype"] = "ci16_le"
        g["echo_twin:sqrt_watt_per_lsb"] = scale
        g["echo_twin:full_scale_dbm"] = 10 * np.log10(full ** 2) + 30
        g["core:description"] = g.get("core:description", "") + "; 16-bit I/Q, P[W] = |I+jQ|^2 * scale^2"
        json.dump(meta, open(out + ".sigmf-meta", "w"), indent=2)
        sig = 10 * np.log10(np.mean(np.abs(np.asarray(x[:min(len(x), 1 << 22)])) ** 2) / scale ** 2)
        q = 10 * np.log10(1 / 6)                                          # quantization noise per complex sample, LSB^2
        print(f"{out}: {len(x)} samples, scale {scale:.3e} sqrt(W)/LSB, full scale {g['echo_twin:full_scale_dbm']:.1f} dBm, "
              f"mean level {sig:.1f} dB re 1 LSB^2 (quantization noise {q:.1f} dB), {clips} clipped values")


if __name__ == "__main__":
    main()
