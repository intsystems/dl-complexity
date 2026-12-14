# DL Complexity

DL Complexity is an experimental PyTorch library for comparing fitted models. It computes information criteria, Bayesian estimates, description lengths and compression-based risk bounds. Each result includes the assumptions and units you need to interpret it.

## Installation

Install with Python 3.11 or later. The package requires PyTorch 2.2 or later.

```bash
python -m pip install dl-complexity
```

In Python, import `dl_complexity`.

## Quickstart

Compute BIC for four observations with normal noise of known standard deviation `1.0`. The fitted mean is `3.0`; the estimator evaluates that fit rather than training a model.

```python
import torch

from dl_complexity import DataSource, ModelContext
from dl_complexity.criteria import BIC
from dl_complexity.integrations.torch import GaussianLikelihood

x = torch.ones(4, 1, dtype=torch.float64)
y = torch.tensor([[1.0], [2.0], [4.0], [5.0]], dtype=torch.float64)
model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
with torch.no_grad():
    model.weight.fill_(3.0)

context = ModelContext(model, likelihood=GaussianLikelihood(sigma=1.0))
data = DataSource.from_tensors(x, y)
result = BIC().estimate(context, data=data)
print(f"{result.primary.value.item():.4f} {result.primary.unit}")  # 18.7378 native_ic
```

## Choosing a method

The BIC result above is a criterion score (`native_ic`), not a length in bits. To compare two models, use the same criterion on the same observations with compatible likelihoods.

| What do you want to measure? | Method | What you need |
| --- | --- | --- |
| Fit with a penalty for model size | AIC, BIC, HQIC | Fitted log-likelihood, parameter count and sample size |
| Predictive fit with a correction for complexity | `WAIC` (WAIC2) | Per-observation log-likelihoods from posterior draws |
| Approximate negative log evidence | WBIC or KFAC-Laplace | Log-likelihoods from a tempered posterior for WBIC, or a MAP fit, prior and curvature for Laplace |
| Variational free energy | `VariationalCode` | Expected negative log-likelihood and KL divergence to the prior |
| Cost of describing a model and the data | `TwoPartMDL` | Encoded model size and negative log-likelihood under the decoded model |
| Cost of predicting labels during training | Blockwise, online or replay prequential coding | A log of prediction costs recorded before training on each block |
| Risk bound for a compressed classifier | `AroraCompressionBound` | A finite model family and a compression certificate over the full sample |

Use `method.check(context, data=data)` to check inputs before estimation. If you already have the required statistics, pass them to `method.estimate(inputs=prepared)`. `ComplexitySuite` runs several estimators and reports missing inputs separately.

### Preparing inputs

Training, sampling and compression are separate from estimation.

- For WAIC and WBIC, `prepare_posterior_log_likelihood` and `prepare_tempered_likelihood` support MALA, ULA and SGLD. WAIC2 uses the sample variance (`ddof=1`).
- For Laplace evidence, use exact curvature for a single Gaussian linear layer, prepare KFAC blocks for supported classification MLPs, or supply your own factors.
- For prequential codes, record predictions during training. A final checkpoint alone cannot recover the history.
- For compression, the library supports pruning, low-rank approximation and quantization. The Arora implementation covers Matrix-Project (Algorithm 1) and the conditional bound in Theorem 2.1, not the full noise-stability construction.

See the [method guide](https://github.com/intsystems/dl-complexity/blob/master/docs/methods.md) for formulas and limitations, and the [experiment guide](https://github.com/intsystems/dl-complexity/blob/master/docs/experiments.md) for comparing rankings against held-out loss.

## Documentation and examples

The [online handbook](https://intsystems.github.io/dl-complexity/) covers installation, method selection, demonstrations, and the generated API reference. The [library guide](https://github.com/intsystems/dl-complexity/blob/master/docs/library_guide.md) explains the workflow and shows how to call the main functions.

### Demos

The [examples directory](https://github.com/intsystems/dl-complexity/blob/master/examples/README.md) brings together five notebooks with saved outputs, six Python examples, and the experiments behind the paper and blog post. The notebooks are in Russian and run on CPU.

| Start here if you want to… | Notebook | Data |
| --- | --- | --- |
| Check the API against analytical results | [Overview and numerical checks](https://github.com/intsystems/dl-complexity/blob/master/examples/demo.ipynb) | Synthetic |
| Compare AIC, BIC, HQIC and two-part MDL with held-out loss | [01 · Model selection](https://github.com/intsystems/dl-complexity/blob/master/examples/01_model_selection.ipynb) | Fashion-MNIST |
| Fit a CNN within a file size and accuracy budget | [02 · Model compression](https://github.com/intsystems/dl-complexity/blob/master/examples/02_model_compression.ipynb) | Fashion-MNIST |
| Compare online, replay and blockwise learning costs | [03 · Learning efficiency](https://github.com/intsystems/dl-complexity/blob/master/examples/03_learning_efficiency.ipynb) | MNIST |
| Study the effect of the prior and diagnose WAIC/WBIC sampling | [04 · Bayesian complexity](https://github.com/intsystems/dl-complexity/blob/master/examples/04_bayesian_complexity.ipynb) | Digits |

To run the notebooks, clone the [repository](https://github.com/intsystems/dl-complexity) and run these commands from its root:

```bash
python -m pip install -e ".[demo]"
python -m jupyterlab examples/
```

Open any notebook. The overview and 04 need no data downloads. Notebooks 01–03 download datasets on first use. Notebooks 01–04 default to `quick`; choose `full` for five training runs. See the [demo guide](https://github.com/intsystems/dl-complexity/blob/master/docs/demo.md) for details.

### Guides

- [Architecture](https://github.com/intsystems/dl-complexity/blob/master/docs/architecture.md) explains the data flow. The [worked BIC example (PDF)](https://github.com/intsystems/dl-complexity/blob/master/presentation/proof-of-concept/main.pdf) follows the quickstart calculation through the estimator API.
- [Prequential coding](https://github.com/intsystems/dl-complexity/blob/master/docs/prequential.md) covers blockwise, online and replay protocols, with and without calibration.
- [Usage guide](https://github.com/intsystems/dl-complexity/blob/master/docs/README.md) and [code walkthrough](https://github.com/intsystems/dl-complexity/blob/master/docs/CODE_WALKTHROUGH.md) explain how to prepare inputs and interpret results.
- [API reference](https://github.com/intsystems/dl-complexity/blob/master/docs/API_REFERENCE.md) lists public signatures. The [source map](https://github.com/intsystems/dl-complexity/blob/master/src/dl_complexity/README.md) describes the modules and core interfaces.

### Development setup

Run from the repository root with Python 3.11 or later:

```bash
python -m pip install -e ".[test,docs]"
python examples/prequential_demo.py
python -m sphinx -b html -W --keep-going docs docs/_build/html
```

Open `docs/_build/html/index.html` for the generated site, including navigation, search, and the API reference. The [installation guide](https://github.com/intsystems/dl-complexity/blob/master/docs/installation.md) covers PowerShell, Linux, macOS, and the checks run in CI.

## References

See the [literature index](https://github.com/intsystems/dl-complexity/blob/master/literature/README.md) for links to the original papers.

## Analytical validation

The [test suite](https://github.com/intsystems/dl-complexity/blob/master/tests/README.md) includes pytest checks on small models with independently known answers. These checks ship with the repository and the source distribution and require no data downloads or large-model training runs.

- `test_analytical_criteria.py` covers Gaussian and Bernoulli maximum-likelihood estimation, ordinary least squares, AIC/BIC/HQIC, and WAIC with an exact discrete posterior.
- `test_analytical_bayesian.py` covers Gaussian evidence, KFAC-Laplace, variational inference, and WBIC.
- `test_analytical_codes_bounds.py` covers sequential codes, the binary codec, pruning, low-rank approximation, quantization, and the implemented Arora bound.
- `test_analytical_integration.py` covers checkpoints, weight norms, and analytical derivatives.

Run these commands from the repository root in an environment with the dependencies listed in `pyproject.toml`:

```bash
python -m pytest -q
python -m pytest -q -k analytical
```

The [test guide](https://github.com/intsystems/dl-complexity/blob/master/tests/README.md) provides derivations, numerical targets, tolerances, and a map of the other test files. Checks cover numerical results, tensor shapes, and calls through the public API. Separate tolerances apply to exact formulas, WAIC on a finite set of posterior draws, and Monte Carlo approximations. The Arora checks cover Matrix-Project and the conditional form of Theorem 2.1.

## Repository layout

- `src/dl_complexity/` contains the core API, criteria, Bayesian estimators, coding, compression, bounds, diagnostics, and PyTorch integrations.
- [`tests/`](https://github.com/intsystems/dl-complexity/blob/master/tests/README.md) contains numerical references, derivations, and checks of the public API.
- [`examples/`](https://github.com/intsystems/dl-complexity/blob/master/examples/README.md) contains the notebooks, standalone scripts and reproduction instructions.
- [Paper experiments](https://github.com/intsystems/dl-complexity/blob/master/examples/paper_experiments/README.md) and [blog experiments](https://github.com/intsystems/dl-complexity/blob/master/examples/blog_experiments/README.md) provide scripts, results, and figures for [the technical report](https://github.com/intsystems/dl-complexity/blob/master/Paper_DL.pdf) and [the blog post](https://github.com/intsystems/dl-complexity/blob/master/Blog_DL.pdf).
- `docs/` contains the Sphinx site, guides, and API documentation generated from docstrings.
- `.github/workflows/docs.yml` builds the documentation and runs prequential coding checks.
- `pyproject.toml` configures the package layout and tests.
- `literature/` indexes the original research papers.

## Citation

If you use DL Complexity in your research,
please cite our software and technical report.

- Technical report: [10.5281/zenodo.25163708](https://doi.org/10.5281/zenodo.25163708)
- Software: [10.5281/zenodo.25164803](https://doi.org/10.5281/zenodo.25164803)

Citation metadata is also available in [CITATION.cff](https://github.com/intsystems/dl-complexity/blob/master/CITATION.cff).

## License

The package is distributed under the [MIT license](https://github.com/intsystems/dl-complexity/blob/master/LICENSE).

See the [changelog](https://github.com/intsystems/dl-complexity/blob/master/CHANGELOG.md) for user-visible changes and the [release checklist](https://github.com/intsystems/dl-complexity/blob/master/docs/releasing.md) for publisher instructions.
