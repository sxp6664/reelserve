#!/usr/bin/env python3
"""Draw the topology benchmark chart from a results/topology_* folder written by bench/topology.sh.

usage: python bench/plot_topology.py [results/topology_YYYYMMDD_HHMM]   (default: the newest)
writes docs/topology_latency.png
"""
import glob, json, os, statistics, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else max((ROOT / "results").glob("topology_*"), key=os.path.getmtime)
runs = defaultdict(dict)                       # (topology, rps) -> {rep: result}
for f in glob.glob(str(folder / "*_rps*_rep*.json")):
    r = json.load(open(f)); rep = int(f.rsplit("_rep", 1)[1].split(".")[0])
    runs[(r["label"], int(r["offered_rps"]))][rep] = r
rps = sorted({k[1] for k in runs})
order = ["onnx", "colocated", "java", "remote"]
name = {"onnx": "In-process ONNX (JNI)", "colocated": "Co-located gRPC", "java": "In-process Java", "remote": "Remote gRPC (Docker)"}
col = {"onnx": "#0072B2", "colocated": "#009E73", "java": "#E69F00", "remote": "#D55E00"}
mk = {"onnx": "o", "colocated": "s", "java": "^", "remote": "D"}
order = [t for t in order if any(k[0] == t for k in runs)]
reps = sorted({rep for v in runs.values() for rep in v})

plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
for t in order:
    med = [statistics.median(r["client_ms"]["p50"] for r in runs[(t, x)].values()) for x in rps]
    axs[0].plot(rps, med, marker=mk[t], color=col[t], lw=1.6, ms=6)
    for rep, ls in zip(reps, ["-", "--", ":", "-."]):
        axs[1].plot(rps, [runs[(t, x)][rep]["client_ms"]["p99"] for x in rps], marker=mk[t], color=col[t], lw=1.2, ms=5, ls=ls)
    axs[2].plot(rps, [statistics.mean(r["fallback_pct"] for r in runs[(t, x)].values()) for x in rps], marker=mk[t], color=col[t], lw=1.6, ms=6)
yt = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
for ax in axs[:2]:
    ax.set_yscale("log"); ax.set_ylim(2.5, 1200)
    ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in yt]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.axhline(100, color="#6B6B6B", lw=0.8, ls=":", zorder=0); ax.grid(axis="y", color="0.9", lw=0.6, zorder=0)
axs[0].text(rps[0] + 2, 112, "100 ms deadline", color="#6B6B6B", fontsize=9)
axs[0].set_ylabel("Client latency (ms, log scale)")
axs[0].set_title("Median latency"); axs[1].set_title(f"p99 latency, each of {len(reps)} runs"); axs[2].set_title("Requests served by fallback")
axs[2].set_ylabel("Fallback to ALS ranking (%)"); axs[2].set_ylim(-4, 104); axs[2].grid(axis="y", color="0.9", lw=0.6, zorder=0)
for ax, letter in zip(axs, "abc"):
    ax.set_xticks(rps); ax.set_xlabel("Offered load (requests/s)"); ax.set_xlim(rps[0] - 12, rps[-1] + 12)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=12, va="bottom")
h = [Line2D([], [], color=col[t], marker=mk[t], lw=1.6, label=name[t]) for t in order]
h += [Line2D([], [], color="0.4", lw=1.2, ls=ls, label=f"p99 run {rep}") for rep, ls in zip(reps, ["-", "--", ":", "-."])]
fig.legend(handles=h, loc="outside lower center", ncols=len(h), fontsize=10)
out = ROOT / "docs" / "topology_latency.png"; out.parent.mkdir(exist_ok=True)
fig.savefig(out)
print(f"wrote {out} from {folder}")
