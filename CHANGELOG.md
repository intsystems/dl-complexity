# Changelog

## 0.1.0

First public release of DL Complexity for Python 3.11+ and PyTorch 2.2+.

- A common estimator API for reporting values, units, components and assumptions.
- Information criteria (AIC, BIC, HQIC and WAIC) and Bayesian estimators (WBIC, variational coding and Laplace evidence using KFAC).
- Two-part MDL, blockwise and online prequential coding, replay and temperature calibration.
- Pruning, low-rank approximation, quantization and a conditional compression-based generalization bound.
- PyTorch integration, documentation, CPU examples and a demonstration notebook.

The API is experimental. These estimators answer different questions; their native scores, description lengths and risk bounds are not interchangeable.
