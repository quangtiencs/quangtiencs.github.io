r"""
Generative classification with distribution heads
=================================================

A discriminative classifier models the class given the input, :math:`p(y \mid x)`. A
generative classifier models how each class generates its inputs, :math:`p(x \mid y)`,
with a prior :math:`\pi_k` of the classes, and classifies by Bayes' rule:

.. math::

    p(y = k \mid x) = \frac{\pi_k \, p(x \mid y = k)}{\sum_j \pi_j \, p(x \mid y = j)}.

Every distribution head of Kleros is a class-conditional density when it receives the
class instead of the input: a :class:`torch.nn.Embedding` maps the class to the raw output
of the head, the head gives the distribution of :math:`x`, and
:class:`~kleros.losses.NLLLoss` trains both by maximum likelihood. Nothing is Bayesian and
no network extracts features. The family of the head is the model:

* :class:`~kleros.layers.IndependentNormal`: Gaussian naive Bayes, the features
  independent within a class;
* :class:`~kleros.layers.MultivariateNormalTriL`: quadratic discriminant analysis (QDA),
  one full covariance per class;
* :class:`~kleros.layers.MixtureMultivariateNormalDiag`: mixture discriminant analysis
  [1]_, several Gaussians per class.

Other features take other heads: :class:`~kleros.layers.IndependentBernoulli` for binary
features, :class:`~kleros.layers.IndependentPoisson` for counts,
:class:`~kleros.layers.IndependentStudentT` for features with outliers.

A model of the inputs gives what a discriminative classifier lacks: a feature that is
missing at prediction time is integrated out exactly, by the same trained model, with the
per-element ``mask`` of the loss. A discriminative classifier imputes the feature, or needs
one network per pattern of missing features.

:class:`~kleros.layers.VariationalGenerativeClassificationCategorical` is a different tool:
a Bayesian last layer, which models the features that a network learns with one Gaussian
per class, keeps a posterior over the class means and trains with the ELBO
(:ref:`sphx_glr_auto_examples_plot_variational_classification.py`). Here the head models
the inputs themselves, in any family of the library, and trains with the NLL.

References
----------
.. [1] Hastie, T. and Tibshirani, R. (1996). Discriminant analysis by Gaussian mixtures.
   Journal of the Royal Statistical Society, Series B, 58(1), 155-176.
   :doi:`10.1111/j.2517-6161.1996.tb02073.x`
"""

# %%
# Two interleaved moons
# ---------------------
# Two classes, 300 training points and 5 000 test points. Neither class is a Gaussian:
# each one is a bent arc, and the two arcs interleave.
import math
from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

K, D = 2, 2  # classes, features


def moons(count: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.randint(0, K, (count,), generator=g)
    a = math.pi * torch.rand(count, generator=g)
    upper = torch.stack([torch.cos(a), torch.sin(a)], -1)
    lower = torch.stack([1.0 - torch.cos(a), 0.5 - torch.sin(a)], -1)
    noise = 0.15 * torch.randn(count, D, generator=g)
    return torch.where((y == 0)[:, None], upper, lower) + noise, y


g = torch.Generator().manual_seed(0)
x_train, y_train = moons(300, g)
x_test, y_test = moons(5000, g)

# %%
# A head per class, and Bayes' rule
# ---------------------------------
# ``proj`` holds one raw output of the head per class, so ``head(proj(y))`` is the
# distribution of the inputs of class ``y``. :class:`~kleros.losses.NLLLoss` with
# ``reduction="none"`` gives :math:`-\log p(x \mid y = k)` per row, summed over the
# features; with a per-element ``mask`` it is the exact marginal density of the observed
# features, for a joint head as well. A masked feature may be NaN.


class GenerativeClassifier(nn.Module):
    def __init__(self, head: kleros.layers.DistributionHead, y: torch.Tensor) -> None:
        super().__init__()
        self.head = head
        self.proj = nn.Embedding(K, head.input_size)  # class -> raw output of the head
        counts = torch.bincount(y, minlength=K).float()
        self.register_buffer("log_prior", torch.log(counts / counts.sum()))
        self.log_density = kleros.losses.NLLLoss(head, reduction="none")

    def class_log_density(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """``log p(x | y = k)`` of every row and every class, of shape ``(n, K)``."""
        n = len(x)
        params = self.head(self.proj.weight.expand(n, K, -1))  # batch shape (n, K)
        x_k = x[:, None, :].expand(n, K, D)
        mask_k = None if mask is None else mask[:, None, :].expand(n, K, D)
        return -self.log_density(params, x_k, mask=mask_k)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """The class probabilities ``p(y | x)``, by Bayes' rule."""
        return (self.log_prior + self.class_log_density(x, mask)).softmax(-1)


def fit_generative(head: kleros.layers.DistributionHead) -> GenerativeClassifier:
    torch.manual_seed(1)
    head.estimate_target_stats_(x_train)  # the inputs are the targets of the head
    model = GenerativeClassifier(head, y_train)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(3000):
        optimizer.zero_grad()
        loss_fn(head(model.proj(y_train)), x_train).backward()
        optimizer.step()
    return model.eval()


generative = {
    "naive Bayes": fit_generative(kleros.layers.IndependentNormal(event_shape=D)),
    "QDA": fit_generative(kleros.layers.MultivariateNormalTriL(event_shape=D)),
    "mixture": fit_generative(
        kleros.layers.MixtureMultivariateNormalDiag(num_components=8, event_shape=D)
    ),
}

# %%
# A discriminative baseline
# -------------------------
# A small network with an :class:`~kleros.layers.IndependentCategorical` head, trained on
# the same points with the cross-entropy. ``features`` selects the inputs it sees: the
# networks on one feature alone are the reference of the section on missing features.


def fit_discriminative(features: list[int]) -> Callable[[torch.Tensor], torch.Tensor]:
    torch.manual_seed(1)
    head = kleros.layers.IndependentCategorical(num_categories=K)
    model = nn.Sequential(
        nn.Linear(len(features), 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(2000):
        optimizer.zero_grad()
        loss_fn(model(x_train[:, features]), y_train).backward()
        optimizer.step()
    model.eval()
    return lambda x: head.probs(model(x[:, features]))


mlp = fit_discriminative([0, 1])

# %%
# The family is the model
# -----------------------
# The test accuracy and the test negative log likelihood (NLL) of the class, lower is
# better.


def report(probs: torch.Tensor) -> str:
    accuracy = float((probs.argmax(-1) == y_test).double().mean())
    nll = float(-probs.gather(-1, y_test[:, None]).clamp_min(1e-12).log().mean())
    return f"accuracy {accuracy:.3f}, NLL {nll:.3f}"


classifiers = {**generative, "MLP": mlp}
with torch.no_grad():
    for name, model in classifiers.items():
        print(f"{name:12s} {report(model(x_test))}")

# %%
# One Gaussian per class, diagonal or full, cannot follow an arc: naive Bayes and QDA
# draw almost the same boundary, which cuts through the tips of both moons. Eight
# diagonal Gaussians per class follow each arc, and the mixture classifies about as well
# as the network; which of the two has the lower NLL changes with the seed. The figure
# shows :math:`p(y = 1 \mid x)`, the probability of the lower moon. Far from the data,
# a generative classifier picks the class whose density has the wider tail there, as in
# the band at the top of the mixture's panel: its probabilities mean little where
# :math:`p(x)` is low, and the last section turns that into a score.
grid = torch.stack(
    torch.meshgrid(torch.linspace(-1.8, 2.8, 201), torch.linspace(-1.3, 1.8, 201), indexing="xy"),
    -1,
).reshape(-1, D)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
for ax, (name, model) in zip(axes, classifiers.items(), strict=True):
    with torch.no_grad():
        prob = model(grid)[:, 1].reshape(201, 201)
    ax.imshow(prob, origin="lower", extent=(-1.8, 2.8, -1.3, 1.8), cmap="RdBu", vmin=0, vmax=1)
    ax.contour(prob, levels=[0.5], extent=(-1.8, 2.8, -1.3, 1.8), colors="k", linewidths=1)
    ax.scatter(
        *x_train.T, c=y_train, cmap="RdBu", vmin=-0.5, vmax=1.5, s=6, edgecolors="k", linewidths=0.2
    )
    ax.set_title(name)
    ax.set_xlabel("$x_1$")
axes[0].set_ylabel("$x_2$")
fig.tight_layout()
plt.show()

# %%
# A missing feature
# -----------------
# Each test point now loses one feature. The generative classifiers mask it and use the
# marginal density of the feature that is left; the network replaces it by its mean on
# the training data, the usual imputation. A network trained on the observed feature
# alone is the reference: it is what a discriminative classifier needs, one network for
# every pattern of missing features, :math:`2^D - 1` of them.
reference = {0: fit_discriminative([0]), 1: fit_discriminative([1])}
for missing in (1, 0):
    observed = 1 - missing
    mask = torch.ones(len(x_test), D, dtype=torch.bool)
    mask[:, missing] = False
    x_masked = x_test.masked_fill(~mask, float("nan"))
    x_imputed = x_test.clone()
    x_imputed[:, missing] = x_train[:, missing].mean()
    print(f"x{missing + 1} missing")
    with torch.no_grad():
        for name, model in generative.items():
            print(f"  {name:22s} {report(model(x_masked, mask))}")
        print(f"  {'MLP, mean imputed':22s} {report(mlp(x_imputed))}")
        print(f"  {f'MLP on x{observed + 1} alone':22s} {report(reference[observed](x_test))}")

# %%
# Naive Bayes and QDA now give the same probabilities: fitted by maximum likelihood, both
# have the same Gaussian marginal of one feature. The mixture, trained once on both
# features, comes close to the network trained on the observed feature alone, for either
# missing feature, without a second network; which of the two is better changes with the
# seed. The imputed network has a far higher NLL in both cases: it stays as confident as
# with both features, as if every test point lay at the mean height of the moons. The
# figure shows :math:`p(y = 1 \mid x_1)` with :math:`x_2` missing: the imputed network
# jumps between the classes where the other two stay unsure.
x1 = torch.linspace(-1.8, 2.8, 301)[:, None]
only_x1 = torch.cat([x1, torch.full_like(x1, float("nan"))], -1)
mask = torch.tensor([True, False]).expand(len(x1), D)
imputed = torch.cat([x1, torch.full_like(x1, float(x_train[:, 1].mean()))], -1)
with torch.no_grad():
    curves = {
        "mixture, marginal": generative["mixture"](only_x1, mask)[:, 1],
        "MLP, mean imputed": mlp(imputed)[:, 1],
        "MLP on x1 alone": reference[0](only_x1)[:, 1],
    }
fig, ax = plt.subplots(figsize=(7, 3.4))
for (label, curve), style in zip(curves.items(), ("-", "--", ":"), strict=True):
    ax.plot(x1[:, 0], curve, style, label=label, linewidth=2)
ax.set_xlabel("$x_1$")
ax.set_ylabel("$p(y = 1 \\mid x_1)$")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The terms of Bayes' rule also give the density of the inputs,
# :math:`\log p(x) = \operatorname{logsumexp}_k (\log \pi_k + \log p(x \mid y = k))`,
# low far from every class, which scores unfamiliar inputs without a second model
# (:ref:`sphx_glr_auto_examples_plot_variational_classification.py` compares such scores).
