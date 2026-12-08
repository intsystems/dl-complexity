# Blog model comparison

This is the experiment in [Blog_DL](../../Blog_DL.pdf). It compares a linear classifier, two MLPs and a one-layer transformer across five paired CPU runs on synthetic sequences. Each model in a pair receives the same 192 training observations, including 48 randomly flipped labels. The original label rule is used for the 2,048 held-out observations.

From the repository root:

```sh
python -m pip install -e . 'matplotlib>=3.8'
python examples/blog_experiments/blog_comparison.py build/blog-experiments
python examples/blog_experiments/plot_blog.py build/blog-experiments
```

The comparison records training and test log-loss, test accuracy, AIC, BIC, and each supported model's two-part code length. The transformer uses attention, which the stock binary codec cannot encode. WAIC reports missing inputs because this experiment supplies fitted checkpoints without posterior draws. The archived run used PyTorch 2.15.0 and Matplotlib 3.11.2.

[Per-run results](results/blog-results.json) · [Training and test log-loss](results/blog-model-comparison.pdf)
