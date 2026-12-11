#!/usr/bin/env python3
"""INA226 serial recorder (host side only).

Replaces the lost Windows/PowerShell recorder. It only reads the lines that the
Pico firmware already emits (pico_time_ms,device,bus_voltage_v,shunt_voltage_mv,
current_ma,power_mw) and prefixes the host UTC timestamp. No value is recomputed.
Python 3.6+ (JetPack 4.6) and pyserial required.
"""
import argparse
import re
import signal
import time
from datetime import datetime, timezone

import serial

HEADER = "timestamp_utc,pico_time_ms,device,bus_voltage_v,shunt_voltage_mv,current_ma,power_mw"
NUM = r"-?\d+(?:\.\d+)?"
LINE_RE = re.compile(
    r"(?<![\d.])(\d+),([A-Za-z0-9_]+),(" + NUM + r"),(" + NUM + r"),(" + NUM + r"),(" + NUM + r")\s*$"
)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--out", required=True, help="raw CSV output path")
    ap.add_argument("--duration-s", type=float, default=0.0, help="0 = until Ctrl+C")
    a = ap.parse_args()

    stop = {"v": False}

    def handler(*_):
        stop["v"] = True

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)

    ok = bad = 0
    started = utc_now()
    t0 = time.monotonic()
    last_report = t0
    with serial.Serial(a.port, 115200, timeout=1) as ser, open(a.out, "w", newline="\n") as f:
        ser.reset_input_buffer()  # drop stale buffered lines so host timestamps are current
        f.write(HEADER + "\n")
        while not stop["v"]:
            if a.duration_s and time.monotonic() - t0 >= a.duration_s:
                break
            raw = ser.readline()
            if not raw:
                continue
            ts = utc_now()
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            m = LINE_RE.search(text)
            if not m:
                bad += 1
                continue
            f.write(ts + "," + ",".join(m.groups()) + "\n")
            ok += 1
            now = time.monotonic()
            if now - last_report >= 10:
                f.flush()
                print("[logger] samples=%d rejected=%d elapsed=%.0fs" % (ok, bad, now - t0), flush=True)
                last_report = now
    ended = utc_now()
    with open(a.out + ".meta.txt", "w", newline="\n") as m:
        m.write("capture_started_utc=%s\ncapture_ended_utc=%s\nport=%s\nsamples=%d\nrejected_lines=%d\n"
                % (started, ended, a.port, ok, bad))
    print("[logger] DONE samples=%d rejected=%d out=%s" % (ok, bad, a.out), flush=True)


if __name__ == "__main__":
    main()
