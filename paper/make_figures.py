#!/usr/bin/env python3
"""Figures for the AIQC'26 paper, drawn from the master CSV (read-only)."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = Path(sys.argv[1])
OUT = Path(sys.argv[2])
R = list(csv.DictReader(open(CSV)))
SHORT = {"raspberry_pi4": "Pi 4", "jetson_nano": "Jetson", "arduino_uno_q": "UNO Q"}
BOARD = {"raspberry_pi4": "Raspberry Pi 4", "jetson_nano": "Jetson Nano", "arduino_uno_q": "Arduino UNO Q"}
key = lambda r: (r["device_id"], r["model"], r["precision"])
D = {key(r): r for r in R}
lat = lambda d, m, p: float(D[(d, m, p)]["official_latency_ms"])
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# Fig. 1: speed-up over FP32
fig, ax = plt.subplots(figsize=(3.5, 2.3))
groups = [(d, m) for d in BOARD for m in ("YOLO26n", "YOLO26s")]
w = 0.36
for i, (d, m) in enumerate(groups):
    for j, (p, c) in enumerate((("FP16", "#2b6cb0"), ("INT8", "#9aa5b1"))):
        s = lat(d, m, "FP32") / lat(d, m, p)
        native = not (d == "jetson_nano" and p == "INT8")
        x = i + (j - 0.5) * w
        ax.bar(x, s, w, color=c, hatch=None if native else "////", edgecolor="white" if native else "#555", linewidth=0.4,
               label=p if i == 0 else None)
        ax.text(x, s + 0.08, f"{s:.2f}" + ("" if native else "*"), ha="center", va="bottom", fontsize=6)
ax.axhline(1.0, color="#444", lw=0.6, ls="--")
ax.text(-0.45, 1.25, "FP32 = 1.0", ha="left", va="bottom", fontsize=6, color="#444")
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([f"{SHORT[d]}\n{m}" for d, m in groups], fontsize=6)
ax.set_ylabel("Speed-up over FP32 (x)")
ax.set_ylim(0, 4.9)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_speedup.pdf")

# Fig. 2: latency vs recall
fig, ax = plt.subplots(figsize=(3.5, 2.5))
col = {"raspberry_pi4": "#c05621", "jetson_nano": "#2f855a", "arduino_uno_q": "#2b6cb0"}
mk = {"FP32": "o", "FP16": "s", "INT8": "^"}
for r in R:
    d, m, p = key(r)
    ax.scatter(float(r["official_latency_ms"]), float(r["detection_recall"]), edgecolors=col[d], marker=mk[p],
               s=26 if m == "YOLO26s" else 20, facecolors=col[d] if m == "YOLO26s" else "none", linewidths=0.9)
ax.set_xscale("log")
ax.set_xlabel("Mean inference latency (ms, log scale)")
ax.set_ylabel("Person recall")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=col[d], marker="o", ls="", label=BOARD[d]) for d in BOARD]
h += [Line2D([], [], color="#333", marker=mk[p], ls="", mfc="none", label=p) for p in mk]
ax.legend(handles=h, frameon=False, fontsize=6, ncol=2, loc="lower left", title="filled = YOLO26s, hollow = YOLO26n", title_fontsize=6)
ax.set_ylim(0.60, 0.84)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_tradeoff.pdf")
print("ok")
