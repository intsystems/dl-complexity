"""Public diagnostics against external rank/ESS oracles and synthetic chains."""

from dataclasses import FrozenInstanceError, replace
import math

import pytest
import torch

from dl_complexity import Provenance
from dl_complexity.errors import InputError
from dl_complexity.integrations.torch import (
    MCMCDiagnostics,
    PosteriorDraws,
    diagnose_chains,
)


def chains(samples=512):
    g = torch.Generator().manual_seed(74)
    return [
        PosteriorDraws(
            torch.randn(samples, 2, generator=g),
            ("weight",),
            torch.randn(samples, 3, generator=g),
            3,
            1.0,
            1.0,
            0.0,
            0.7,
            Provenance("model", "data", "likelihood"),
            i,
        )
        for i in range(4)
    ]


def test_tied_rank_and_ess_oracle():
    # Fixed independent reference: ArviZ 0.23.4 rhat, ess and mcse (no runtime dependency).
    xs = torch.tensor(
        [
            [((t // 3 + 1) * (i + 1) * 7) % 31 + i * 0.1 for t in range(64)]
            for i in range(3)
        ],
        dtype=torch.float64,
    )
    series = [replace(c, parameters=x[:, None]) for c, x in zip(chains(64), xs)]
    stats = diagnose_chains(series).parameters
    assert stats.rank_rhat.item() == pytest.approx(1.003006399478)
    assert stats.folded_rhat.item() == pytest.approx(0.985705511812)
    assert stats.rhat.item() == stats.rank_rhat.item()
    assert stats.bulk_ess.item() == pytest.approx(91.913227424374)
    assert stats.tail_ess.item() == pytest.approx(75.63581279389)
    assert stats.mcse_mean.item() == pytest.approx(0.901010398378)


def test_independent_draws_and_waic_se_without_side_effects():
    runs = chains(1025)
    before = [(c.parameters.clone(), c.log_likelihood.clone()) for c in runs]
    rng = torch.get_rng_state()
    report = diagnose_chains(runs)
    assert torch.equal(torch.get_rng_state(), rng)
    for c, (params, ll) in zip(runs, before):
        assert torch.equal(params, c.parameters) and torch.equal(ll, c.log_likelihood)
    assert isinstance(report, MCMCDiagnostics)
    with pytest.raises(FrozenInstanceError):
        report.num_draws = 0
    assert report.num_chains == 4 and report.num_draws == 1025
    assert report.acceptance_rates == (0.7,) * 4
    stats = report.parameters
    assert stats.rhat.dtype == torch.float64 and stats.rhat.device.type == "cpu"
    assert (stats.rhat < 1.01).all() and (stats.bulk_ess > 2000).all()
    assert (stats.tail_ess > 2000).all()
    assert report.total_log_likelihood.rhat.shape == (1,)
    assert report.pointwise_log_likelihood.rhat.shape == (3,)
    assert report.criterion == "WAIC"
    ll = torch.stack([c.log_likelihood.double() for c in runs])
    waic = -2 * (ll.exp().mean(1).log() - ll.var(1)).sum(1)
    assert report.chain_estimates == pytest.approx(waic.tolist())
    assert report.criterion_mcse == pytest.approx(waic.std().item() / 2)


def test_tempered_and_localized_chains():
    runs = [replace(c, beta=1 / math.log(3), acceptance_rate=None) for c in chains()]
    report = diagnose_chains(runs)
    expected = torch.stack([-c.log_likelihood.double().sum(1).mean() for c in runs])
    assert report.criterion == "WBIC"
    assert report.chain_estimates == pytest.approx(expected.tolist())
    assert report.criterion_mcse == pytest.approx(expected.std().item() / 2)
    assert report.pointwise_log_likelihood is None
    assert report.acceptance_rates == (None,) * 4
    localized = diagnose_chains([replace(c, localization=1.0) for c in runs])
    assert localized.criterion is localized.criterion_mcse is None


def test_nonstationary_location_scale_and_autocorrelation():
    runs = chains(1024)
    for c in runs:
        c.parameters[:, 0] += 5 * c.seed
        c.parameters[:, 1] *= 10**c.seed
        c.log_likelihood[:, 0] = c.log_likelihood[:, 0].cumsum(0)
    report = diagnose_chains(runs)
    assert report.parameters.rank_rhat[0] > 1.1
    assert report.parameters.folded_rhat[1] > 1.1
    assert report.pointwise_log_likelihood.bulk_ess[0] < 100
    assert any("R-hat" in w for w in report.warnings)
    assert any("ESS" in w for w in report.warnings)


def test_degenerate_chains_warn_instead_of_claiming_convergence():
    a = replace(chains()[0], seed=None, provenance=None)
    a.parameters[:, 0] = 2
    report = diagnose_chains([a, a])
    for term in ("constant", "undefined", "Identical", "seed", "identity"):
        assert any(term in w for w in report.warnings)
    assert report.parameters.rhat[0].isnan()
    assert report.parameters.bulk_ess[0].isnan()
    assert report.parameters.rhat[1].isfinite()


@pytest.mark.parametrize("s", [2, 7, 8, 11])
def test_short_chains(s):
    report = diagnose_chains(chains(s))
    assert any("Short chains" in w for w in report.warnings)
    assert report.parameters.bulk_ess.isfinite().all().item() == (s >= 8)


@pytest.mark.parametrize(
    "change",
    [
        dict(seed=0),
        dict(names=("other",)),
        dict(beta=0.3),
        dict(localization=0.5),
        dict(prior_precision=2),
        dict(n=4),
        dict(provenance=Provenance(data_id="different")),
        dict(acceptance_rate=1.2),
        dict(parameters=torch.ones(16, 1)),
        dict(log_likelihood=torch.ones(15, 3)),
        dict(parameters=torch.full((16, 2), math.nan)),
        dict(log_likelihood=torch.full((16, 3), math.inf)),
    ],
)
def test_invalid_chains(change):
    a, b = chains(16)[:2]
    with pytest.raises(InputError):
        diagnose_chains([a, replace(b, **change)])


def test_insufficient_runs_and_draws():
    with pytest.raises(InputError):
        diagnose_chains(chains()[:1])
    with pytest.raises(InputError):
        diagnose_chains(chains(1))


def test_total_likelihood_overflow_is_rejected():
    runs = chains(12)
    runs[0] = replace(
        runs[0], log_likelihood=torch.full((12, 3), 1e308, dtype=torch.float64)
    )
    with pytest.raises(InputError, match="total log likelihood"):
        diagnose_chains(runs)


def test_diagnostics_of_sampler_output_do_not_change_model_or_rng():
    from dl_complexity import DataSource, ModelContext
    from dl_complexity.integrations.torch import (
        GaussianLikelihood,
        Langevin,
        sample_posterior,
    )

    model = torch.nn.Linear(1, 1, bias=False).double()
    values = torch.arange(3, dtype=torch.float64)[:, None]
    data = DataSource.from_tensors(values, values, data_id="train")
    context = ModelContext(model, likelihood=GaussianLikelihood(1.0))
    before = model.weight.detach().clone()
    rng = torch.get_rng_state()
    runs = [
        sample_posterior(
            context, data=data, sampler=Langevin(0.01, 20, seed=i), prior_precision=1.0
        )
        for i in (0, 1)
    ]
    report = diagnose_chains(runs)
    assert report.num_draws == 20
    assert model.training and torch.equal(model.weight, before)
    assert torch.equal(torch.get_rng_state(), rng)
