"""Compare trained classifiers on a synthetic sequence task on CPU."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from dl_complexity import ComplexitySuite, DataSource, ModelContext
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.compression import BinaryModelCodec
from dl_complexity.criteria import AIC, BIC, WAIC
from dl_complexity.integrations.torch import (
    CategoricalLikelihood,
    prepare_fit_statistics,
)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(4, 16)
        self.position = nn.Parameter(torch.zeros(6, 16))
        self.attention = nn.TransformerEncoderLayer(
            d_model=16, nhead=2, dim_feedforward=32, dropout=0, batch_first=True
        )
        self.classify = nn.Linear(6 * 16, 2)

    def forward(self, x):
        hidden = self.attention(self.embed(x) + self.position)
        return self.classify(hidden.flatten(1))


def sample(n, generator):
    x = torch.randn(n, 6, 4, generator=generator)
    logits = 2.5 * x[:, 0, 0] - 1.5 * x[:, 5, 1]
    y = (torch.rand(n, generator=generator) < logits.sigmoid()).long()
    return x, y


@torch.no_grad()
def evaluate(model, x, y, test_x, test_y):
    model.eval()
    ctx = ModelContext(model, likelihood=CategoricalLikelihood())
    data = DataSource.from_tensors(x, y)
    fit = prepare_fit_statistics(ctx, data=data)
    methods = {"aic": AIC(), "bic": BIC(), "waic": WAIC()}
    inputs = {"aic": fit, "bic": fit}
    if not isinstance(model, TinyTransformer):
        codec = BinaryModelCodec("quantized", bits=8)
        methods["mdl"] = TwoPartMDL(unit="bits")
        inputs["mdl"] = prepare_two_part(ctx, data=data, codec=codec)
    report = ComplexitySuite(methods, errors="collect").estimate(
        context=ctx, data=data, inputs=inputs
    )
    test = prepare_fit_statistics(ctx, data=DataSource.from_tensors(test_x, test_y))
    row = {
        "parameters": fit.k,
        "train_nll": -fit.log_likelihood.item() / fit.n,
        "test_nll": -test.log_likelihood.item() / test.n,
        "test_accuracy": (model(test_x).argmax(1) == test_y).float().mean().item(),
        "aic": report["aic"].result.primary.value.item(),
        "bic": report["bic"].result.primary.value.item(),
        "waic_status": report["waic"].requirements.status.name,
    }
    if "mdl" in report:
        mdl = report["mdl"].result
        row.update(
            model_bits=mdl.quantities["model"].value.item(),
            label_bits=mdl.quantities["data"].value.item(),
            total_bits=mdl.primary.value.item(),
        )
    else:
        try:
            BinaryModelCodec("quantized", bits=8).encode(model)
        except ValueError as exc:
            if "unsupported architecture" not in str(exc):
                raise
            row["codec_status"] = str(exc)
        else:
            raise RuntimeError("The transformer codec path should now be evaluated")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = []
    for seed in (7, 8, 9, 10, 11):
        train_rng = torch.Generator().manual_seed(seed)
        x, y = sample(192, train_rng)
        flipped = torch.randperm(len(y), generator=train_rng)[:48]
        y[flipped] = 1 - y[flipped]
        test_x, test_y = sample(2048, torch.Generator().manual_seed(seed + 1000))
        torch.manual_seed(seed + 100)
        models = {
            "Linear": nn.Sequential(nn.Flatten(), nn.Linear(24, 2)),
            "Small MLP": nn.Sequential(
                nn.Flatten(), nn.Linear(24, 16), nn.Tanh(), nn.Linear(16, 2)
            ),
            "Wide MLP": nn.Sequential(
                nn.Flatten(),
                nn.Linear(24, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 2),
            ),
            "Tiny transformer": TinyTransformer(),
        }
        for name, model in models.items():
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            for _ in range(200):
                optimizer.zero_grad()
                F.cross_entropy(model(x), y).backward()
                optimizer.step()
            rows.append(
                {"seed": seed, "model": name, **evaluate(model, x, y, test_x, test_y)}
            )
    output = output_dir / "blog-results.json"
    output.write_text(
        json.dumps({"torch_version": str(torch.__version__), "runs": rows}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
