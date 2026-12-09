"""Explicit, post-sampling diagnostics (Vehtari et al., 2021, doi:10.1214/20-BA1221).

See https://mc-stan.org/docs/reference-manual/analysis.html for conventions.
All numerical diagnostics use detached CPU float64 values, not the sampler RNG.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ...errors import InputError
from .sampling import PosteriorDraws


@dataclass(frozen=True)
class ChainMetrics:
    """One value per coordinate. Undefined diagnostics are NaN, not zero."""

    rank_rhat: Tensor
    folded_rhat: Tensor
    rhat: Tensor
    bulk_ess: Tensor
    tail_ess: Tensor
    mcse_mean: Tensor


@dataclass(frozen=True)
class MCMCDiagnostics:
    """Diagnostics for equal-length independent runs of one target.

    Parameters follow the flattened sampler order. Total log likelihood has
    one coordinate; pointwise values follow observation order for WAIC only.
    Acceptance rates include warmup (None for unadjusted samplers). The
    criterion MCSE is the sample SD of per-chain estimates divided by the
    square root of the chain count, NOT the MCSE of a pooled WAIC estimate.
    Units: WAIC on its native scale, WBIC in nats. Warnings are heuristics;
    their absence does not prove convergence or independence.
    """

    num_chains: int
    num_draws: int
    parameters: ChainMetrics
    total_log_likelihood: ChainMetrics
    pointwise_log_likelihood: ChainMetrics | None
    acceptance_rates: tuple[float | None, ...]
    criterion: str | None
    chain_estimates: tuple[float, ...]
    criterion_mcse: float | None
    warnings: tuple[str, ...]


def _normal_scores(x):
    # [coordinates, chains, draws]. Midranks in the pooled sample, including ties.
    flat = x.flatten(1)
    ordered = flat.sort().values
    left = torch.searchsorted(ordered, flat)
    right = torch.searchsorted(ordered, flat, right=True)
    ranks = (left + right + 1).double() / 2
    return torch.special.ndtri((ranks - 0.375) / (flat.size(1) + 0.25)).reshape_as(x)


def _rhat(x):
    within = x.var(-1).mean(-1)
    between = x.mean(-1).var(-1)
    return (1 - 1 / x.size(-1) + between / within).sqrt()


def _ess(x):
    """Split-chain ESS with Geyer's initial positive, monotone lag pairs."""
    _, m, n = x.shape
    # Zero padding avoids circular correlations. Divide every lag by n.
    size = 1 << (2 * n - 1).bit_length()
    fft = torch.fft.rfft(x - x.mean(-1, keepdim=True), n=size)
    acov = torch.fft.irfft(fft.abs().square().mean(1), n=size)[:, :n] / n
    within = acov[:, :1] * (n / (n - 1))
    var_plus = acov[:, :1] + x.mean(-1).var(-1, keepdim=True)
    rho = 1 - (within - acov) / var_plus
    rho[:, 0] = 1
    # Stan's antithetic correction: give the last positive even lag half weight.
    end = max(2, 2 * ((n - 4) // 2))
    pairs = rho[:, :end].reshape(len(x), -1, 2).sum(-1)
    monotone = pairs.cummin(1).values.clamp_min(0)
    last = 2 * (monotone > 0).sum(1, keepdim=True)
    tail = rho.gather(1, last).squeeze(1).clamp_min(0)
    tau = -1 + 2 * monotone.sum(1) + tail
    return (m * n / tau.clamp_min(1 / math.log10(m * n))).masked_fill(
        var_plus[:, 0] == 0, math.nan
    )


def _metrics(values, label, warnings):
    # Keep whole chains for the mean's SD and discard only the central odd
    # draw for split diagnostics. Chunk coordinates to bound FFT workspace.
    m, s, d = values.shape
    if s < 8:
        return ChainMetrics(*(values.new_full((d,), math.nan) for _ in range(6)))
    chunks = []
    for part in values.split(max(1, 262144 // (m * s)), dim=2):
        full = part.permute(2, 0, 1)
        n = s // 2
        x = torch.cat((full[:, :, :n], full[:, :, -n:]), dim=1)
        pooled = x.flatten(1)
        lo, median, hi = torch.quantile(pooled, x.new_tensor([0.05, 0.5, 0.95]), dim=1)
        scores = _normal_scores(x)
        rank = _rhat(scores)
        folded = _rhat(_normal_scores((x - median[:, None, None]).abs()))
        tail = torch.minimum(
            *(_ess((x <= q[:, None, None]).double()) for q in (lo, hi))
        )
        mcse = full.flatten(1).std(1) / _ess(x).sqrt()
        chunks.append(
            torch.stack(
                (rank, folded, torch.maximum(rank, folded), _ess(scores), tail, mcse)
            )
        )
    metrics = ChainMetrics(*torch.cat(chunks, dim=1))
    if (values.amax((0, 1)) == values.amin((0, 1))).any():
        warnings.append(f"{label}: constant coordinates")
    if any(not t.isfinite().all() for t in chunks):
        warnings.append(f"{label}: undefined diagnostics")
    if (metrics.rhat > 1.01).any():
        warnings.append(f"{label}: R-hat > 1.01")
    if ((metrics.bulk_ess < 100 * m) | (metrics.tail_ess < 100 * m)).any():
        warnings.append(f"{label}: ESS below 100 per chain")
    return metrics


def _validate(chains):
    if (
        not isinstance(chains, Sequence)
        or len(chains) < 2
        or not all(isinstance(c, PosteriorDraws) for c in chains)
    ):
        raise InputError("Provide at least two PosteriorDraws")
    first = chains[0]
    seen = set()
    for c in chains:
        for t in (c.parameters, c.log_likelihood):
            if (
                not isinstance(t, Tensor)
                or t.ndim != 2
                or t.size(0) < 2
                or not t.size(1)
                or not t.is_floating_point()
                or not t.isfinite().all()
            ):
                raise InputError(
                    "Expected finite floating matrices with at least two draws"
                )
        if (
            not c.names
            or c.parameters.shape != first.parameters.shape
            or c.names != first.names
            or c.n != first.n
            or c.log_likelihood.shape != (first.parameters.size(0), c.n)
        ):
            raise InputError("Incompatible chain dimensions or parameter names")
        if (
            not all(
                math.isfinite(v) for v in (c.beta, c.prior_precision, c.localization)
            )
            or c.beta <= 0
            or c.prior_precision <= 0
            or c.localization < 0
            or c.beta != first.beta
            or c.prior_precision != first.prior_precision
            or c.localization != first.localization
            or c.provenance != first.provenance
        ):
            raise InputError("Incompatible target or provenance")
        if c.acceptance_rate is not None and not 0 <= c.acceptance_rate <= 1:
            raise InputError("Invalid acceptance rate")
        if c.seed is not None:
            if c.seed in seen:
                raise InputError("Independent chains require distinct seeds")
            seen.add(c.seed)


@torch.no_grad()
def diagnose_chains(chains: Sequence[PosteriorDraws]) -> MCMCDiagnostics:
    """Check existing draws without running inference or changing an estimator.

    Supply two or more independent chains with at least two draws each.
    Keep observation order and transforms identical across runs: metadata
    cannot establish this. Fewer than eight draws give undefined split
    diagnostics. R-hat above 1.01 and ESS below 100 per chain trigger warnings.
    Only unlocalized ordinary and WBIC targets get criterion estimates.

    Raises:
        InputError: Invalid draws, inconsistent targets or reused seeds.
    """
    from ...bayesian import TemperedLikelihood, WBIC
    from ...criteria import PosteriorLogLikelihood, WAIC

    _validate(chains)
    first = chains[0]
    m, s = len(chains), first.parameters.size(0)
    warnings = []
    if s < 8:
        warnings.append("Short chains: need at least eight draws for split diagnostics")
    elif s < 12:
        warnings.append("Short chains: ESS uses only one lag pair")
    if any(c.seed is None for c in chains):
        warnings.append("Unknown seed: cannot check independence")
    if not first.provenance or not first.provenance.data_id:
        warnings.append("Missing data identity: verify matching observations and order")

    params = torch.stack([c.parameters.to("cpu", torch.float64) for c in chains])
    ll = torch.stack([c.log_likelihood.to("cpu", torch.float64) for c in chains])
    total = ll.sum(-1, keepdim=True)
    if not total.isfinite().all():
        raise InputError("Nonfinite total log likelihood")
    if any(torch.equal(params[i], params[j]) for i in range(m) for j in range(i)):
        warnings.append("Identical parameter chains: check independence")

    criterion, estimates, pointwise = None, (), None
    if first.localization == 0 and first.beta == 1:
        criterion = "WAIC"
        pointwise = _metrics(ll, "pointwise log likelihood", warnings)
        estimates = tuple(
            WAIC().estimate(inputs=PosteriorLogLikelihood(x)).primary.value.item()
            for x in ll
        )
    elif (
        first.localization == 0
        and first.n > 1
        and math.isclose(first.beta, 1 / math.log(first.n), rel_tol=1e-6, abs_tol=1e-12)
    ):
        criterion = "WBIC"
        estimates = tuple(
            WBIC()
            .estimate(inputs=TemperedLikelihood(x[:, 0], first.n, first.beta))
            .primary.value.item()
            for x in total
        )
    error = (
        torch.tensor(estimates, device="cpu", dtype=torch.float64).std().item()
        / math.sqrt(m)
        if estimates
        else None
    )
    return MCMCDiagnostics(
        m,
        s,
        _metrics(params, "parameters", warnings),
        _metrics(total, "total log likelihood", warnings),
        pointwise,
        tuple(c.acceptance_rate for c in chains),
        criterion,
        estimates,
        error,
        tuple(warnings),
    )
