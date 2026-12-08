"""Plot mean losses and the range over five splits from blog-results.json."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output_dir", type=Path)
root = parser.parse_args().output_dir
runs = json.loads((root / "blog-results.json").read_text())["runs"]
names = list(dict.fromkeys(row["model"] for row in runs))
fig, ax = plt.subplots(figsize=(6.25, 2.25), layout="constrained")
for key, label, color, offset, marker in (
    ("train_nll", "Train (flipped labels)", "#26776a", -0.12, "o"),
    ("test_nll", "Test (original labels)", "#a4552e", 0.12, "s"),
):
    groups = [[r[key] for r in runs if r["model"] == name] for name in names]
    centers = [mean(group) for group in groups]
    ax.errorbar(
        [index + offset for index in range(len(names))],
        centers,
        yerr=[
            [c - min(g) for c, g in zip(centers, groups)],
            [max(g) - c for c, g in zip(centers, groups)],
        ],
        color=color,
        fmt=marker,
        capsize=4,
        label=label,
    )
ax.set(
    xticks=range(len(names)),
    xticklabels=names,
    ylabel="Log-loss (nats / label)",
    xlim=(-0.4, len(names) - 0.6),
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.18)
ax.legend(frameon=False, loc="upper left")
fig.savefig(root / "blog-model-comparison.pdf")
