"""Render the two-host request latency figure from the release reruns."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#006b70", "#929ba3")
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
for ax, name, filename, fast in zip(axes, ["GeForce RTX 5090", "Ryzen 7 7700 · 8 threads"],
                                    ["gpu", "cpu"], ["cached", "packed"]):
    data = json.loads((ROOT / f"results/narrow-{filename}.json").read_text())
    for y, request in [(1, "64+32"), (0, "256+8")]:
        for offset, engine, color in zip([.18, -.18], [fast, "bf16"], COLORS):
            samples = [sum(pair) for row in data["rows"] if row["engine"] == engine and row["case"] == request
                       for pair in row["prefill_decode_ms"]]
            median = statistics.median(samples)
            ax.barh(y + offset, median, height=.28, color=color)
            ax.annotate(f"{median:,.1f}", (median, y + offset), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color="#192a35")
    ax.set_title(name, loc="left", fontsize=12, weight="bold", pad=12)
    ax.set_yticks([1, 0], ["64+32", "256+8"])
    ax.set_xlabel("Median request latency (ms)")
    ax.set_xlim(0, 115 if filename == "gpu" else 2250)
    ax.set_xticks([0, 25, 50, 75, 100] if filename == "gpu" else [0, 500, 1000, 1500, 2000])
    ax.set_ylim(-.48, 1.53)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e6e9", linewidth=.7)
    ax.tick_params(length=0, pad=5, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.legend([Patch(color=c) for c in COLORS], ["Q16.16 integer", "PyTorch BF16"], loc="upper center",
           bbox_to_anchor=(.5, 1), frameon=False, ncol=2)
fig.subplots_adjust(left=.085, right=.985, bottom=.18, top=.78, wspace=.28)
fig.savefig(ROOT / "publication/request-latency.png", dpi=170, facecolor="white")
