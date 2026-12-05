"""Render the prefill method figure from paired GPU samples."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "results/prefill-methods.json").read_text())["rows"]
cols = [(64, "cached"), (64, "streamed"), (256, "cached"), (256, "streamed")]
types = ["q16", "int16", "wide"]
matrix = []
for state in types:
    values = []
    for n, layout in cols:
        med = {}
        for m in ("crt", "limbs"):
            med[m] = statistics.median(sample[0] for row in rows
                if (row["state_weights"], row["prompt_tokens"], row["layout"], row["method"]) == (state, n, layout, m)
                for sample in row["prefill_decode_ms"])
        values.append(med["crt"] / med["limbs"])
    matrix.append(values)
fig, ax = plt.subplots(figsize=(8, 3.5))
cmap = LinearSegmentedColormap.from_list("time_ratio", ["#dfae85", "#f7f6f2", "#58a7a4"])
ax.imshow(matrix, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(1, vmin=.89, vmax=2.1))
for i, line in enumerate(matrix):
    for j, ratio in enumerate(line):
        ax.text(j, i, f"{ratio:.2f}×", ha="center", va="center", color="#12292d", fontsize=13, weight="bold")
ax.set_xticks(range(len(cols)), [f"{n} tokens\n{layout}" for n,layout in cols])
ax.set_yticks(range(3), ["Two-byte weights\nQ16.16 state", "Two-byte weights\nQ16.48 state", "Original weights\nQ16.48 state"])
ax.tick_params(length=0, pad=8)
for side in ax.spines.values():
    side.set_visible(False)
for i in (.5, 1.5):
    ax.axhline(i, color="white", lw=2)
for i in (.5, 1.5, 2.5):
    ax.axvline(i, color="white", lw=2)
fig.text(.02,.94,"RTX 5090 prefill  ·  CRT time / byte-limb time",fontsize=15,weight="bold")
fig.text(.02,.86,"A ratio above 1 favors byte limbs. Each cell compares the same checkpoint and state.",fontsize=10)
fig.subplots_adjust(left=.22, right=.985, bottom=.2, top=.78)
fig.savefig(ROOT / "publication/prefill-methods.png", dpi=170, facecolor="white")
