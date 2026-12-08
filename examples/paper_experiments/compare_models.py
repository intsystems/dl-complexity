"""Compare trained linear and MLP classifiers on five shared splits."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dl_complexity import ComplexitySuite, DataSource, ModelContext
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.compression import BinaryModelCodec
from dl_complexity.criteria import BIC
from dl_complexity.integrations.torch import (
    CategoricalLikelihood,
    prepare_fit_statistics,
)
from examples.prequential_demo import DemoConfig, make_data


@torch.no_grad()
def evaluate(model, train, test):
    model.eval()
    context = ModelContext(model, likelihood=CategoricalLikelihood())
    data = DataSource.from_tensors(*train)
    codec = BinaryModelCodec("quantized", bits=8)
    stats = prepare_fit_statistics(context, data=data)
    coded = prepare_two_part(context, data=data, codec=codec)
    suite = ComplexitySuite({"bic": BIC(), "mdl": TwoPartMDL(unit="bits")})
    outcomes = suite.estimate(
        context=context, data=data, inputs={"bic": stats, "mdl": coded}
    )
    bic = outcomes["bic"].result.primary.value.item()
    mdl = outcomes["mdl"].result
    test_stats = prepare_fit_statistics(context, data=DataSource.from_tensors(*test))
    decoded = codec.decode(codec.encode(model)).eval()
    decoded_stats = prepare_fit_statistics(
        ModelContext(decoded, likelihood=CategoricalLikelihood()),
        data=DataSource.from_tensors(*test),
    )
    accuracy = (model(test[0]).argmax(1) == test[1]).double().mean().item()
    return {
        "k": stats.k,
        "train_nll": -float(stats.log_likelihood) / stats.n,
        "test_nll": -float(test_stats.log_likelihood) / test_stats.n,
        "decoded_test_nll": -float(decoded_stats.log_likelihood) / decoded_stats.n,
        "accuracy": accuracy,
        "bic": bic,
        "model_bits": mdl.quantities["model"].value.item(),
        "label_bits": mdl.quantities["data"].value.item(),
        "total_bits": mdl.primary.value.item(),
    }


def plot_paired_models(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (test_axis, train_axis) = plt.subplots(
        1, 2, figsize=(6.2, 2.05), layout="constrained"
    )
    for ax, key, units, places in (
        (test_axis, "test_nll", "Held-out NLL (nats / label)", 1),
        (train_axis, "train_nll", "Training NLL (nats / label)", 1),
    ):
        for seed in range(7, 12):
            values = [r[key] / places for r in rows if r["seed"] == seed]
            ax.plot([0, 1], values, "-o", color="#245e72", alpha=0.65, markersize=4)
        ax.set(
            xlim=(-0.25, 1.25),
            xticks=[0, 1],
            xticklabels=["Linear", "MLP"],
            ylabel=units,
        )
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "paired-models.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for seed in range(7, 12):
        train = make_data(DemoConfig(seed=seed))
        test = make_data(DemoConfig(n=4096, seed=seed + 1000))
        torch.manual_seed(seed + 100)
        models = {
            "Linear": nn.Linear(2, 2, dtype=torch.float64),
            "MLP": nn.Sequential(
                nn.Linear(2, 8, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(8, 2, dtype=torch.float64),
            ),
        }
        for name, model in models.items():
            optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
            for _ in range(80):
                optimizer.zero_grad()
                F.cross_entropy(model(train[0]), train[1]).backward()
                optimizer.step()
            rows.append({"seed": seed, "model": name, **evaluate(model, train, test)})
    (output / "compare.json").write_text(json.dumps(rows, indent=2) + "\n")
    plot_paired_models(rows, output)


if __name__ == "__main__":
    main()
