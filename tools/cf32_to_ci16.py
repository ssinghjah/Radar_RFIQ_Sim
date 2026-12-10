#!/usr/bin/env python3
"""Convert a SigMF cf32_le I/Q recording to ci16_le.

Each I and Q value x (in sqrt(W)) becomes round(x / scale), clipped to +-32767, where scale is in sqrt(W) per LSB.
The default scale, 1e-8 sqrt(W)/LSB, is the one echo_twin uses for --iq-format ci16, so the output matches a direct
16-bit run. With --auto, the scale is chosen so the largest |I| or |Q| in the file maps to --peak LSB instead.

The file is processed in chunks, so recordings larger than memory work. The output .sigmf-meta copies the input
metadata, sets core:datatype to ci16_le and records the scale as echo_twin:sqrt_watt_per_lsb.
To get back to sqrt(W): x = int16_value * scale.

Usage:
  python3 cf32_to_ci16.py out_h100/LW1_rx                       # writes out_h100/LW1_rx_ci16.sigmf-{data,meta}
  python3 cf32_to_ci16.py out_h100/LW1_rx -o /tmp/LW1_ci16      # choose the output base name
  python3 cf32_to_ci16.py out_h100/LW1_rx --scale 5e-9          # finer steps, larger values
  python3 cf32_to_ci16.py out_h100/LW1_rx --auto --peak 30000   # fill the 16-bit range
"""
import argparse
import json
import os
import sys

import numpy as np

CHUNK = 1 << 22  # complex samples per chunk (32 MiB of cf32)


def base_name(path):
    for ext in (".sigmf-data", ".sigmf-meta"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def chunks(path):
    with open(path, "rb") as f:
        while True:
            v = np.fromfile(f, dtype="<f4", count=2 * CHUNK)
            if v.size == 0:
                return
            yield v


def main():
    ap = argparse.ArgumentParser(description="Convert SigMF cf32_le I/Q to ci16_le.")
    ap.add_argument("input", help="input recording (base name, .sigmf-data or .sigmf-meta)")
    ap.add_argument("-o", "--output", help="output base name (default: <input>_ci16)")
    ap.add_argument("--scale", type=float, default=1e-8, help="sqrt(W) per LSB (default 1e-8, as echo_twin)")
    ap.add_argument("--auto", action="store_true", help="choose the scale from the file's peak value")
    ap.add_argument("--peak", type=float, default=30000, help="LSB value of the peak with --auto (default 30000)")
    a = ap.parse_args()

    src = base_name(a.input)
    dst = a.output and base_name(a.output) or src + "_ci16"
    data_in, meta_in = src + ".sigmf-data", src + ".sigmf-meta"
    if os.path.abspath(dst) == os.path.abspath(src):
        sys.exit("output would overwrite the input; choose another -o")

    meta = {"global": {}, "captures": [{"core:sample_start": 0}], "annotations": []}
    if os.path.exists(meta_in):
        with open(meta_in) as f:
            meta = json.load(f)
        dt = meta["global"].get("core:datatype", "cf32_le")
        if dt != "cf32_le":
            sys.exit(f"input datatype is {dt}, expected cf32_le")
    else:
        print(f"note: {meta_in} not found; assuming cf32_le and writing minimal metadata", file=sys.stderr)

    size = os.path.getsize(data_in)
    if size % 8:
        sys.exit(f"{data_in}: size {size} is not a whole number of cf32 samples")
    n = size // 8

    peak = 0.0
    if a.auto:  # first pass: largest |I| or |Q|
        for v in chunks(data_in):
            peak = max(peak, float(np.max(np.abs(v))))
        if peak == 0.0:
            sys.exit("the recording is all zeros; --auto cannot choose a scale")
        a.scale = peak / a.peak
    if not a.scale > 0:
        sys.exit("--scale must be positive")

    clipped = 0
    with open(dst + ".sigmf-data", "wb") as out:
        for v in chunks(data_in):
            q = np.rint(v.astype(np.float64) / a.scale)
            clipped += int(np.count_nonzero(np.abs(q) > 32767))
            np.clip(q, -32767, 32767, out=q)
            q.astype("<i2").tofile(out)

    g = meta.setdefault("global", {})
    g["core:datatype"] = "ci16_le"
    g["echo_twin:sqrt_watt_per_lsb"] = a.scale
    g["core:description"] = (g.get("core:description", "") + f" (converted from cf32_le, {a.scale:g} sqrt(W)/LSB)").strip()
    with open(dst + ".sigmf-meta", "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"{n} samples -> {dst}.sigmf-data ({4 * n / 1e6:.1f} MB), scale {a.scale:g} sqrt(W)/LSB")
    if a.auto:
        print(f"peak |I| or |Q| = {peak:g} sqrt(W) -> {a.peak:g} LSB")
    if clipped:
        print(f"warning: {clipped} I/Q values clipped at +-32767 ({100 * clipped / (2 * n):.4f}%); "
              f"use a larger --scale or --auto", file=sys.stderr)


if __name__ == "__main__":
    main()
