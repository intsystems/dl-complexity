# References

| Paper | Relevance to DL Complexity |
| --- | --- |
| P. Grünwald, [A Tutorial Introduction to the Minimum Description Length Principle](https://arxiv.org/abs/math/0406077) | Two-part codes and the connection between MDL and Bayesian inference in §2.6.3. |
| A. Graves, [Practical Variational Inference for Neural Networks](https://papers.nips.cc/paper/4329-practical-variational-inference-for-neural-networks) | Variational objectives as description lengths for neural networks. |
| H. Ritter, A. Botev, D. Barber, [A Scalable Laplace Approximation for Neural Networks](https://openreview.net/forum?id=Skdvd2xAZ) ([UCL repository](https://discovery.ucl.ac.uk/id/eprint/10080902/)) | Laplace approximation using Kronecker-factored curvature. |
| J. Bornschein, Y. Li, M. Hutter, [Sequential Learning of Neural Networks for Prequential MDL](https://arxiv.org/abs/2210.07931) | Blockwise and online coding, replay, and calibration. |
| S. Arora et al., [Stronger Generalization Bounds for Deep Nets via a Compression Approach](https://proceedings.mlr.press/v80/arora18b.html) | Network compression and the resulting generalization bound. |

## Дополнительные методические темы

- AIC, BIC и HQIC: определения, соглашения о знаке log-likelihood и подсчёт эффективного
  числа параметров должны быть зафиксированы до реализации.
- WAIC: нужны posterior samples и pointwise log-likelihood; это не просто функция от
  одной обученной сети.
- WBIC: требует ожидания log-likelihood при tempered posterior, обычно с
  `beta = 1 / log(n)`.
- Длины следует хранить в одной базовой единице; перевод: `bits = nats / ln(2)`.
