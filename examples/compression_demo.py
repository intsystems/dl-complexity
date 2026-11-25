"""Score three compressed model codes and an Arora certificate on a tiny MLP."""

import torch
from torch import nn
from torch.nn.functional import one_hot

from dl_complexity import ComplexitySuite, DataSource, ModelContext
from dl_complexity.bounds import AroraCompressionBound, prepare_arora_projection
from dl_complexity.coding import TwoPartMDL, prepare_two_part
from dl_complexity.compression import (
    AroraMatrixProject,
    BinaryModelCodec,
    MagnitudePruning,
)
from dl_complexity.integrations.torch import CategoricalLikelihood


@torch.no_grad()
def main():
    dtype = torch.float64
    model = nn.Sequential(
        nn.Linear(2, 2, bias=False, dtype=dtype),
        nn.ReLU(),
        nn.Linear(2, 2, bias=False, dtype=dtype),
    ).eval()
    model[0].weight.copy_(torch.tensor([[2, 0], [0, 1]], dtype=dtype))
    model[2].weight.copy_(torch.tensor([[2, 1], [1, 2]], dtype=dtype))
    context = ModelContext(model, likelihood=CategoricalLikelihood())

    # Fix an exact orthogonal basis and a finite alphabet before sampling data.
    basis = torch.tensor(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
        dtype=dtype,
    ).reshape(4, 2, 2)
    projector = AroraMatrixProject(
        {"0.weight": basis, "2.weight": basis}, torch.arange(-8, 9, dtype=dtype)
    )
    projected = projector.project(model)

    labels = torch.randint(2, (32,), generator=torch.Generator().manual_seed(0))
    data = DataSource.from_tensors(one_hot(labels, num_classes=2).to(dtype), labels)
    codecs = {
        "pruning": BinaryModelCodec("sparse", transform=MagnitudePruning(0.5)),
        "low_rank": BinaryModelCodec("low_rank", rank=1),
        "quantization": BinaryModelCodec("quantized", bits=2),
    }
    prepared = {
        name: prepare_two_part(context, data=data, codec=codec)
        for name, codec in codecs.items()
    }
    prepared["arora"] = prepare_arora_projection(
        model,
        projected,
        data,
        margin=0.5,
        helper_is_data_independent=True,
        alphabet_is_data_independent=True,
    )
    methods = {name: TwoPartMDL(unit="bits") for name in codecs}
    methods["arora"] = AroraCompressionBound(delta=0.05)
    outcomes = ComplexitySuite(methods).estimate(data=data, inputs=prepared)
    for name, outcome in outcomes.items():
        result = outcome.result
        if name in codecs:
            print(
                f"{name}: {float(result.quantities['model'].value):.0f} model bits, "
                f"{float(result.quantities['per_observation'].value):.3f} total bits/observation"
            )
        else:
            print(f"{name}: {float(result.primary.value):.3f} upper bound on 0–1 risk")


if __name__ == "__main__":
    main()
