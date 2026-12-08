# DL Complexity paper experiments

These two CPU experiments extend the [demo notebook](../demo.ipynb). Both use synthetic data and need no dataset downloads. The archived runs used Python 3.12.7, PyTorch 2.15.0, and Matplotlib 3.11.2.

## Reproduce from the repository root

```sh
python -m pip install -e . 'matplotlib>=3.8'
python -m examples.paper_experiments.compare_models build/paper-experiments
python -m examples.paper_experiments.precision_figures build/paper-experiments
```

## Linear classifier versus MLP

The two models share each of five train/test pairs from the [prequential demo's generator](../prequential_demo.py). Each pair has 192 training and 4,096 test observations, using training seeds 7–11 and corresponding test seeds 1007–1011. Models use full-batch Adam for 80 steps with learning rate 0.03. The library prepares likelihood statistics, computes BIC on the training data, serializes both models at eight bits per index, and scores the decoded models to obtain the two-part code.

| Mean over pairs | Linear | MLP |
|---|---:|---:|
| Train NLL (nats per label) | 0.32875 | 0.30691 |
| Test NLL (nats per label) | 0.37217 | 0.39156 |
| Training BIC (criterion scale) | 157.79 | 338.67 |
| Model bits | 4,084.80 | 9,009.60 |
| Training label bits | 91.06 | 85.01 |
| Total bits | 4,175.86 | 9,094.61 |

The synthetic generator has linear log-odds. The paired results describe this setup. The BIC calculation uses raw parameter count and the finite-step fits.

[Per-run results](results/compare.json) · [Paired train and test NLL](results/paired-models.pdf)

## Weight precision versus sample size

A fixed four-class ReLU teacher generates one stream of 20,000 labeled observations. Its weights, Gaussian inputs and categorical labels use a generator seeded with zero. For each nested sample prefix, the script evaluates every integer precision from 1 to 16 bits per index and a dense reference. The two-part score charges the serialized model plus the ideal label length under its decoded predictions. The model is encoded without retraining.

| Number of labels | Best bits per index | Minimum total bits |
|---|---:|---:|
| 1,000 | 4 | 19,547 |
| 2,500 | 4 | 20,557 |
| 5,000 | 5 | 22,043 |
| 10,000 | 5 | 23,864 |
| 20,000 | 6 | 27,309 |

The nested prefixes share one teacher and one stream. The minimum is selected on the labels being encoded.

[Full precision results](results/precision.json) · [Sweep at 20,000 labels](results/precision-sweep.pdf) · [Effect of sample size](results/sample-size.pdf)
