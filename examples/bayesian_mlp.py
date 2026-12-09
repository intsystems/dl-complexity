"""Small CPU classification example: MAP/KFAC and mean-field variational coding."""

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import cross_entropy

from dl_complexity.bayesian import (
    KFACLaplace,
    VariationalCode,
    prepare_mlp_kfac,
    prepare_variational_terms,
)
from prequential_demo import DemoConfig, make_data, make_learner


def main():
    torch.manual_seed(7)
    config = DemoConfig()
    x, y = make_data(config)
    model = make_learner(config).model
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=80, line_search_fn="strong_wolfe"
    )

    def objective():
        optimizer.zero_grad()
        # Total NLL and the same unit-precision Gaussian prior used below.
        loss = cross_entropy(model(x), y, reduction="sum")
        loss = loss + 0.5 * sum(p.square().sum() for p in model.parameters())
        loss.backward()
        return loss

    optimizer.step(objective)
    factors = prepare_mlp_kfac(model, x, y, prior_precision=1.0)
    print(
        "Approx. negative log evidence (nats):",
        KFACLaplace().estimate(inputs=factors).primary.value.item(),
    )

    params = dict(model.named_parameters())
    sizes = [p.numel() for p in params.values()]
    mean = nn.Parameter(nn.utils.parameters_to_vector(model.parameters()).detach())
    log_std = nn.Parameter(torch.full_like(mean, -2.0))
    prior = Normal(torch.zeros_like(mean), torch.ones_like(mean))

    def total_nll(theta):
        weights = {k: v.view_as(params[k]) for k, v in zip(params, theta.split(sizes))}
        logits = torch.func.functional_call(model, weights, (x,))
        return cross_entropy(logits, y, reduction="sum")

    def terms(samples):
        return prepare_variational_terms(
            Normal(mean, log_std.exp()), prior, total_nll, n_samples=samples, n=len(x)
        )

    optimizer = torch.optim.Adam([mean, log_std], lr=0.03)
    code = VariationalCode()
    for _ in range(200):
        optimizer.zero_grad()
        code.estimate(inputs=terms(4)).primary.value.backward()
        optimizer.step()
    with torch.no_grad():
        result = code.estimate(inputs=terms(128))
        for label, key in [
            ("model", "kl_divergence"),
            ("data", "expected_nll"),
            ("total", "negative_elbo"),
        ]:
            print(label, "bits:", result.quantities[key].to("bits").value.item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
