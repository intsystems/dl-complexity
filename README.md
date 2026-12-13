# DL Complexity

A PyTorch library and experimental toolkit for comparing measures of deep learning model complexity.

Compare fitted models using information criteria, Bayesian approximations, description lengths, and compression-based bounds. Each result records its units and assumptions; the numbers are not interchangeable. This is an experimental research toolkit, not a universal measure of neural network complexity.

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

## Documentation and examples

The [online handbook](https://intsystems.github.io/dl-complexity/) covers installation, method selection, demonstrations, and the generated API reference. The [library guide](https://github.com/intsystems/dl-complexity/blob/master/docs/library_guide.md) explains the workflow and shows how to call the main functions.

### Demos

The [examples directory](examples/README.md) brings together five notebooks with saved outputs, six Python examples, and the experiments behind the paper and blog post. The notebooks are in Russian and run on CPU.

| Start here if you want to… | Notebook | Data |
| --- | --- | --- |
| Check the API against analytical results | [Overview and numerical checks](examples/demo.ipynb) | Synthetic |
| Compare AIC, BIC, HQIC and two-part MDL with held-out loss | [01 · Model selection](examples/01_model_selection.ipynb) | Fashion-MNIST |
| Fit a CNN within a file size and accuracy budget | [02 · Model compression](examples/02_model_compression.ipynb) | Fashion-MNIST |
| Compare online, replay and blockwise learning costs | [03 · Learning efficiency](examples/03_learning_efficiency.ipynb) | MNIST |
| Study the effect of the prior and diagnose WAIC/WBIC sampling | [04 · Bayesian complexity](examples/04_bayesian_complexity.ipynb) | Digits |

From the repository root:

```bash
python -m pip install -e ".[demo]"
python -m jupyterlab examples/
```

Open any notebook. The overview and 04 need no data downloads. Notebooks 01–03 download datasets on first use. Notebooks 01–04 default to `quick`; choose `full` for five training runs. See the [demo guide](docs/demo.md) for details.

### Guides

The [prequential coding guide](https://github.com/intsystems/dl-complexity/blob/master/docs/prequential.md) covers blockwise, online, and replay coding, along with calibration. The [user documentation](https://github.com/intsystems/dl-complexity/blob/master/docs/README.md) provides a quick start and guidance on choosing an estimator. The [code walkthrough](https://github.com/intsystems/dl-complexity/blob/master/docs/CODE_WALKTHROUGH.md) covers calls, formulas, and limitations. See the [API reference](https://github.com/intsystems/dl-complexity/blob/master/docs/API_REFERENCE.md) for public signatures and the [source map](https://github.com/intsystems/dl-complexity/blob/master/src/dl_complexity/README.md) for module boundaries and core interfaces.

### Development setup

Run from the repository root with Python 3.11 or later:

```bash
python -m pip install -e ".[test,docs]"
python examples/prequential_demo.py
python -m sphinx -b html -W --keep-going docs docs/_build/html
```

Open `docs/_build/html/index.html` for the generated site, including navigation, search, and the API reference. The [installation guide](https://github.com/intsystems/dl-complexity/blob/master/docs/installation.md) covers PowerShell, Linux, macOS, and the checks run in CI.

## Research goals

Parameter count gives little insight into why highly overparameterized networks generalize. This project studies complexity through the cost of describing a model and its data and through approximations to Bayesian evidence. It implements theoretically motivated estimators through a common interface and tests how well they predict generalization.

The central question is **how the values and rankings of complexity estimates relate to test negative log-likelihood (NLL), the generalization gap, and model stability as sample size, architecture, and regularization change.**

Code lengths are reported in nats or bits, including a per-observation value where applicable. Each estimator records its assumptions, components, computation time, and configuration. AIC and BIC have their own assumptions and scales, which the project reports alongside the results.

## Methods and ownership

| Area | Methods | Owner |
| --- | --- | --- |
| Classical criteria and basic MDL | AIC, BIC, HQIC, WAIC, WBIC, and two-part MDL | Alyabushev |
| Bayesian codes | Variational coding, KFAC-Laplace approximation to evidence, and the connection to MDL | Dementiev |
| Sequential codes | Blockwise and online prequential coding, replay, and calibration | Kurdyukov |
| Compression-based estimates | Pruning, low-rank approximation, quantization, and a compression-based generalization bound | Chirkov |

Each owner documents the formula and assumptions, implements the method through the shared interface, and provides a minimal reproducible example and unit tests. Methods that are harder to implement are first evaluated on small MLPs or CNNs, with scaling work following the proof of concept.

## Architecture and benchmark plan

```mermaid
flowchart LR
    A[Model + data + training artifacts] --> B[Estimator API]
    B --> C[Classical / MDL]
    B --> D[Bayesian]
    B --> E[Prequential]
    B --> F[Compression]
    C & D & E & F --> G[ComplexityResult: value, unit, components, metadata]
    G --> H[Benchmark runner]
    H --> I[Tables, plots and report]
```

The project uses Python 3.11 or later, PyTorch, pytest, and Sphinx with MyST and the Read the Docs theme. NumPy, SciPy, pandas, scikit-learn, and coverage measurement are part of the planned experimental toolkit. Curvature estimation can use a KFAC or Laplace backend while the public API stays independent of the backend.

The benchmark plan specifies the random seed, data split, and training budget. It compares MLPs and CNNs of different widths, depths, and regularization strengths on synthetic data, followed by MNIST and Fashion-MNIST. Planned outputs include the complexity score, test NLL, generalization gap, runtime, memory use, and rank correlation with generalization performance.

## Team responsibilities

| Contributor | Responsibilities and deliverables |
| --- | --- |
| **Alyabushev** | Joint planning, benchmark protocol and proof of concept, AIC/BIC/HQIC, WAIC/WBIC, two-part MDL, and the final comparison tables. |
| **Dementiev** | Joint planning, variational coding, KFAC-Laplace evidence, package integration and API consistency, test infrastructure, and a coverage target above 90%. |
| **Kurdyukov** | Joint planning, blockwise and online/replay prequential coding, public API documentation, worked examples, and a reproducible final demo. |
| **Chirkov** | Joint planning, compression-based estimates and bounds, a blog post interpreting the results, and a 3–5-page technical report covering the abstract, introduction, methods, and experiments. |

Each contributor reviews at least one other contributor's branch. The proposed review cycle is Alyabushev → Dementiev → Kurdyukov → Chirkov → Alyabushev.

## Milestones

1. **Tech meeting 1.** Agree on formulas, units, the API, datasets, and the experimental plan.
2. **Tech meeting 2.** Present an end-to-end proof of concept using the shared interface, along with draft documentation, the blog post, and the technical report.
3. **Checkpoint.** Integrate the methods into an installable package and review the contributions.
4. **Tech meeting 3.** Run the shared benchmarks, reach the coverage target of over 90%, and present the demo and conclusions.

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
- [`examples/`](examples/README.md) contains the notebooks, standalone scripts and reproduction instructions.
- [Paper experiments](https://github.com/intsystems/dl-complexity/blob/master/examples/paper_experiments/README.md) and [blog experiments](https://github.com/intsystems/dl-complexity/blob/master/examples/blog_experiments/README.md) provide scripts, results, and figures for [the technical report](https://github.com/intsystems/dl-complexity/blob/master/Paper_DL.pdf) and [the blog post](https://github.com/intsystems/dl-complexity/blob/master/Blog_DL.pdf).
- `docs/` contains the Sphinx site, guides, and API documentation generated from docstrings.
- `.github/workflows/docs.yml` builds the documentation and runs prequential coding checks.
- `pyproject.toml` configures the package layout and tests.
- `literature/` indexes the original research papers.
- `presentation/` contains the architecture and BIC proof-of-concept slides, along with earlier slides in the archive.

The package is imported as `dl_complexity`. Call an estimator with `method.estimate(context, data=data)` or pass prepared inputs with `method.estimate(inputs=prepared)`. `ComplexitySuite` runs several methods and reports any missing inputs. Each result keeps its kind, units, and components, including the distinction between native criterion scores, description lengths, and risk bounds. Model training and preparation of posterior draws, curvature, and prefix predictions are explicit steps.

The library supports WAIC2 (`ddof=1`), WBIC from supplied tempered log-likelihoods, negative ELBO for a given variational distribution and prior, and KFAC with explicit factors. The library includes exact preparation for a single Gaussian linear layer and KFAC block preparation for supported classification MLPs. The prequential implementations cover blockwise CI and FS, online coding, and uniform-prefix replay. Weight-only compression uses the binary codec.

The Arora implementation includes Matrix-Project (Algorithm 1) and the conditional bound from Theorem 2.1 with a certificate over the full sample. WAIC and WBIC use sampled weights, with `prepare_posterior_log_likelihood` and `prepare_tempered_likelihood` supporting PyTorch sampling via MALA, ULA, or SGLD.

## Presentations

The main presentation covers the library architecture and the BIC proof of concept in six English-language slides. See the [PDF](https://github.com/intsystems/dl-complexity/blob/master/presentation/proof-of-concept/main.pdf), the [LaTeX source](https://github.com/intsystems/dl-complexity/blob/master/presentation/proof-of-concept/main.tex), and the [build instructions](https://github.com/intsystems/dl-complexity/blob/master/presentation/README.md). The Tech Meeting 1 slides are available in the [archive](https://github.com/intsystems/dl-complexity/blob/master/presentation/archive/tech-meeting-1/dl_complexity_presentation.pdf).

## Citation

If you use DL Complexity in your research,
please cite our software and technical report.

- Technical report: https://doi.org/10.5281/zenodo.25163708
- Software: https://doi.org/10.5281/zenodo.25164803

Citation metadata is also available in [CITATION.cff](https://github.com/intsystems/dl-complexity/blob/master/CITATION.cff).

## License

The package is distributed under the [MIT license](https://github.com/intsystems/dl-complexity/blob/master/LICENSE).

See the [changelog](https://github.com/intsystems/dl-complexity/blob/master/CHANGELOG.md) for user-visible changes and the [release checklist](https://github.com/intsystems/dl-complexity/blob/master/docs/releasing.md) for publisher instructions.
