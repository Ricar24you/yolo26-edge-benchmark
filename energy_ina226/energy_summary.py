#!/usr/bin/env python3
"""Energy summary for one benchmark run (standard library only, Python 3.6+).

Input: raw CSV from ina226_serial_logger.py and a window file with
benchmark_start_utc=... / benchmark_end_utc=... written on the benchmarked device.
Method (same as the FP32 rows): samples inside the window, trapezoidal integration
of power_mw over host timestamps; window = first-to-last sample in the window;
avg_power = energy / window; voltage and current are sample means.
"""
import argparse
import csv
import json
import re
from datetime import datetime, timezone


def parse_ts(s):
    s = s.strip().rstrip("Z")
    m = re.match(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:\+00:00)?$", s)
    if not m:
        raise ValueError("bad timestamp: " + s)
    frac = (m.group(2) or "0")[:6].ljust(6, "0")
    return datetime.strptime(m.group(1) + "." + frac, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)


def read_window(path):
    d = {}
    with open(path) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                d[k] = v
    return parse_ts(d["benchmark_start_utc"]), parse_ts(d["benchmark_end_utc"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--window", required=True)
    ap.add_argument("--measured", type=int, default=1000)
    ap.add_argument("--out", required=True, help="summary JSON path")
    a = ap.parse_args()

    start, end = read_window(a.window)
    rows = []
    with open(a.raw, newline="") as f:
        for r in csv.DictReader(f):
            t = parse_ts(r["timestamp_utc"])
            if start <= t <= end:
                rows.append((t, float(r["bus_voltage_v"]), float(r["current_ma"]) / 1000.0,
                             float(r["power_mw"]) / 1000.0))
    if len(rows) < 2:
        raise SystemExit("ERROR: fewer than 2 samples inside the window")
    rows.sort(key=lambda x: x[0])
    t0 = rows[0][0]
    ts = [(r[0] - t0).total_seconds() for r in rows]
    energy = sum((rows[i][3] + rows[i + 1][3]) / 2.0 * (ts[i + 1] - ts[i]) for i in range(len(rows) - 1))
    window_s = ts[-1] - ts[0]
    gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    v = [r[1] for r in rows]
    cur = [r[2] for r in rows]
    out = {
        "benchmark_start_utc": start.isoformat(),
        "benchmark_end_utc": end.isoformat(),
        "energy_samples": len(rows),
        "energy_window_s": window_s,
        "avg_bus_voltage_v_exp": sum(v) / len(v),
        "min_bus_voltage_v_exp": min(v),
        "max_bus_voltage_v_exp": max(v),
        "avg_current_a_est": sum(cur) / len(cur),
        "avg_power_w_est": energy / window_s,
        "total_energy_j_est": energy,
        "j_per_measured_inference_est": energy / a.measured,
        "inferences_per_j_est": a.measured / energy,
        "max_sample_gap_s": max(gaps),
        "mean_sample_interval_s": window_s / (len(rows) - 1),
        "integration": "trapezoidal over host timestamp_utc, first-to-last sample inside benchmark window",
        "raw_file": a.raw,
    }
    with open(a.out, "w", newline="\n") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    for k, val in out.items():
        print("%-30s %s" % (k, val))


if __name__ == "__main__":
    main()
