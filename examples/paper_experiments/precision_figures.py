"""Recreate the quantization figures with dl_complexity, PyTorch and Matplotlib."""

import argparse
from pathlib import Path
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from dl_complexity import DataSource, ModelContext
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.compression import BinaryModelCodec
from dl_complexity.integrations.torch import CategoricalLikelihood

SIZES = [1000, 2500, 5000, 10000, 20000]
PRECISIONS = range(1, 17)


@torch.no_grad()
def measure():
    g = torch.Generator().manual_seed(0)
    model = nn.Sequential(
        nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4)
    )
    for parameter in model.parameters():
        parameter.copy_(
            torch.randn(parameter.shape, generator=g)
            * (3.0 / math.sqrt(parameter.shape[-1]))
        )
    x = torch.randn(SIZES[-1], 8, generator=g)
    y = torch.multinomial(model(x).softmax(-1), 1, generator=g).squeeze(-1)
    ctx = ModelContext(model, likelihood=CategoricalLikelihood())
    estimator = TwoPartMDL(unit="bits")
    costs = {}
    for n in SIZES:
        data = DataSource.from_tensors(x[:n], y[:n])
        rows = {}
        for label in [*PRECISIONS, "dense"]:
            codec = (
                BinaryModelCodec("dense")
                if label == "dense"
                else BinaryModelCodec("quantized", bits=label)
            )
            result = estimator.estimate(
                inputs=prepare_two_part(ctx, data=data, codec=codec)
            )
            rows[label] = {
                k: float(result.quantities[k].value) for k in ("model", "data", "total")
            }
        costs[n] = rows
    return costs


def figures(costs, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    rows = costs[SIZES[-1]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.35, 2.5), layout="constrained")
    for key, name, color, mark in [
        ("total", "Total", "#18465b", "o"),
        ("model", "Model", "#497c65", "s"),
        ("data", "Labels", "#aa5924", "^"),
    ]:
        a.plot(
            PRECISIONS,
            [rows[i][key] / 1000 for i in PRECISIONS],
            label=name,
            color=color,
            marker=mark,
            markersize=3,
            linewidth=1.4,
        )
    a.set_yscale("log")
    a.set(
        xlabel="Bits per weight index",
        ylabel="Thousands of bits (log scale)",
        xticks=[1, 4, 8, 12, 16],
        title="A   All 16 precisions",
    )
    a.legend(frameon=False, fontsize=8)
    b.plot(
        range(4, 13),
        [rows[i]["total"] / 1000 for i in range(4, 13)],
        marker="o",
        color="#18465b",
        markersize=4,
    )
    best_precision = min(PRECISIONS, key=lambda bits: rows[bits]["total"])
    best_total = rows[best_precision]["total"]
    b.scatter(
        best_precision,
        best_total / 1000,
        s=55,
        facecolors="white",
        edgecolors="#18465b",
        zorder=4,
    )
    b.annotate(
        f"{best_precision} bits: {best_total:,.0f} bits",
        (best_precision, best_total / 1000),
        (6.2, 25.95),
        fontsize=8,
    )
    b.axhline(40, color="#777", linestyle="--")
    b.text(4.1, 39.25, "Uniform labels", color="#555", va="top", fontsize=8)
    b.set(
        xlabel="Bits per weight index",
        ylabel="Total (thousands of bits)",
        xticks=[4, 6, 8, 10, 12],
        ylim=(25.5, 41.5),
        title="B   Around the minimum",
    )
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(output / "precision-sweep.pdf")
    plt.close(fig)

    best = [min(PRECISIONS, key=lambda i: costs[n][i]["total"]) for n in SIZES]
    fig, ax = plt.subplots(figsize=(6.35, 2.25), layout="constrained")
    pos = range(len(SIZES))
    models = [costs[n][i]["model"] / n for n, i in zip(SIZES, best)]
    labels = [costs[n][i]["data"] / n for n, i in zip(SIZES, best)]
    ax.bar(pos, models, width=0.55, label="Model / number of labels", color="#497c65")
    ax.bar(
        pos,
        labels,
        bottom=models,
        width=0.55,
        label="Conditional labels / number of labels",
        color="#dfa675",
    )
    ax.axhline(2, linestyle="--", color="#273642", label="Uniform code (2 bits/label)")
    for j, (model, label, precision) in enumerate(zip(models, labels, best)):
        ax.text(j, model + label + 0.4, f"{precision}-bit", ha="center", fontsize=8)
    ax.set(
        xticks=list(pos),
        xticklabels=[f"{n:,}" for n in SIZES],
        xlabel="Number of labels in prefix",
        ylabel="Total bits per label",
        ylim=(0, max(m + l for m, l in zip(models, labels)) * 1.18),
    )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(output / "sample-size.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    costs = measure()
    figures(costs, output)
    (output / "precision.json").write_text(json.dumps(costs, indent=2) + "\n")


if __name__ == "__main__":
    main()
