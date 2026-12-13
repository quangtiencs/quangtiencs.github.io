"""
Random Fourier features: a Gaussian process from a linear last layer
====================================================================

A Bayesian linear last layer knows how far an input is from the training features along
the directions those features span. Between two clusters of data the features of a
network interpolate, so the layer stays confident there. A Gaussian process does not: its
uncertainty depends on the distance to the training data itself.

:class:`~kleros.layers.RandomFourierFeatures` closes most of that gap with one fixed
layer. It maps its input to the cosines and sines of random projections, such that the
inner product of two outputs estimates the Gaussian kernel of the two inputs. A
:class:`~kleros.layers.VariationalRegressionNormal` head on top is then an approximate
Gaussian process, with no inducing points to place.

This example shows the kernel estimate, then compares three last layers on the same
backbone: the variational head alone, the variational head on random Fourier features,
and :class:`~kleros.layers.SparseGPRegressionNormal`.
"""

# %%
# The kernel estimate
# -------------------
# The inner product of two outputs is an unbiased estimate of
# :math:`\exp(-\lVert x - x' \rVert^2 / 2\ell^2)`. It is exact at distance 0, because
# every output has norm 1, and its error falls as one over the square root of the number
# of outputs.
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
distance = torch.linspace(0, 4, 200)[:, None]
fig, ax = plt.subplots(figsize=(6, 3.2))
for out_features in (16, 128, 1024):
    layer = kleros.layers.RandomFourierFeatures(
        in_features=1, out_features=out_features, lengthscale=1.0
    )
    with torch.no_grad():
        estimate = layer(distance) @ layer(torch.zeros(1, 1)).T
    ax.plot(distance[:, 0], estimate[:, 0], label=f"{out_features} outputs")
    error = (estimate[:, 0] - torch.exp(-0.5 * distance[:, 0] ** 2)).abs().max()
    print(f"{out_features:5d} outputs: largest error {float(error):.3f}")
ax.plot(distance[:, 0], torch.exp(-0.5 * distance[:, 0] ** 2), "k--", lw=1, label="kernel")
ax.set_xlabel("distance, in lengthscales")
ax.set_ylabel("inner product of the outputs")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Two clusters of data
# --------------------
# The toy task of DUE (van Amersfoort et al., 2021): a sum of cosines observed in two
# clusters, with a gap between them and nothing beyond them.
rng = np.random.RandomState(2)
frequency = torch.tensor(rng.randn(30), dtype=torch.float32)
phase = torch.tensor(rng.rand(30) * 2 * math.pi, dtype=torch.float32)


def truth(x: torch.Tensor) -> torch.Tensor:
    return torch.cos(frequency * x + phase).sum(-1, keepdim=True)


def inputs(n: int) -> torch.Tensor:
    side = torch.where(torch.rand(n, 1) < 0.5, -5.0, 5.0)
    return side + torch.randn(n, 1).clamp(-2, 2)


torch.manual_seed(0)
x_train, x_test = inputs(1000), inputs(1000)
y_train = truth(x_train) + 0.05 * torch.randn(1000, 1)
y_test = truth(x_test) + 0.05 * torch.randn(1000, 1)
x_grid = torch.linspace(-15, 15, 601)[:, None]
regions = {
    "near the data": x_test,
    "in the gap": 4 * torch.rand(1000, 1) - 2,
    "beyond the data": torch.where(torch.rand(1000, 1) < 0.5, -1.0, 1.0)
    * (9 + 6 * torch.rand(1000, 1)),
}


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(
            in_features=width, out_features=width, coeff=0.95
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.linear(x))


def backbone() -> nn.Module:
    first = kleros.layers.SpectralLinear(in_features=1, out_features=128, coeff=0.95)
    return nn.Sequential(first, *[Block(128) for _ in range(4)])


# %%
# Three last layers
# -----------------
# The random features sit between the backbone and the head. Two things differ from a
# plain variational head. ``estimate_lengthscale_`` sets the lengthscale of the kernel
# from the features of the training inputs, once, before training: the layer refuses to
# run without one. And the head takes ``prior_scale=1.0``, because the outputs of the
# layer have norm 1; its default assumes features of order 1 each.


def train(kind: str) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(1)
    body = backbone()
    if kind == "random Fourier features":
        features = kleros.layers.RandomFourierFeatures(in_features=128, out_features=128)
        with torch.no_grad():
            features.estimate_lengthscale_(body(x_train))
        head = kleros.layers.VariationalRegressionNormal(
            in_features=128, event_shape=1, prior_scale=1.0
        )
        model = nn.Sequential(body, features, head)
    elif kind == "sparse GP":
        head = kleros.layers.SparseGPRegressionNormal(
            in_features=128, event_shape=1, num_inducing=20
        )
        with torch.no_grad():
            head.init_inducing_(body(x_train))
        model = nn.Sequential(body, head)
    else:
        head = kleros.layers.VariationalRegressionNormal(in_features=128, event_shape=1)
        model = nn.Sequential(body, head)
    head.estimate_target_stats_(y_train)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3000):
        batch = torch.randint(0, len(y_train), (128,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    return model.eval(), head


kinds = ("variational", "random Fourier features", "sparse GP")
models = {kind: train(kind) for kind in kinds}

# %%
# Predictions and epistemic uncertainty
# -------------------------------------
# The bands are the 90 % predictive intervals; the lower panels show the epistemic
# standard deviation.
fig, axes = plt.subplots(2, 3, figsize=(13, 5.5), sharex=True, height_ratios=(2, 1))
x = x_grid[:, 0]
for col, (name, (model, head)) in enumerate(models.items()):
    with torch.no_grad():
        p = model(x_grid)
        band = head.quantiles(p, (0.05, 0.95))[:, 0]
        epistemic = head.epistemic_stddev(p)[:, 0]
        mean = head.mean(p)[:, 0]
    ax = axes[0, col]
    ax.fill_between(x, band[:, 0], band[:, 1], alpha=0.3, label="90 % interval")
    ax.plot(x, mean, label="mean")
    ax.plot(x, truth(x_grid)[:, 0], "k--", lw=0.8, label="truth")
    ax.scatter(x_train[:, 0], y_train[:, 0], s=2, c="k", alpha=0.3)
    ax.set_ylim(-12, 12)
    ax.set_title(name)
    axes[1, col].plot(x, epistemic)
    axes[1, col].set_ylim(0, 3.5)
axes[1, 0].set_ylabel("epistemic stddev")
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Accuracy and uncertainty by region
# ----------------------------------
# The test negative log likelihood (NLL, lower is better), and the median epistemic
# standard deviation near the data, in the gap and beyond the data.
for name, (model, head) in models.items():
    with torch.no_grad():
        nll = float(-head.log_prob(model(x_test), y_test).mean())
        spread = {
            region: float(head.epistemic_stddev(model(xs)).median())
            for region, xs in regions.items()
        }
    ratio = spread["in the gap"] / spread["near the data"]
    print(
        f"{name}: test NLL {nll:.2f}; epistemic stddev "
        + ", ".join(f"{region} {value:.2f}" for region, value in spread.items())
        + f"; gap / data {ratio:.0f}"
    )
features = models["random Fourier features"][0][1]
print(f"lengthscale after training: {features.lengthscale.item():.1f}")
print(f"trained weights of the layer: {[name for name, _ in features.named_parameters()]}")

# %%
# What the random features add, and what they do not
# ---------------------------------------------------
# The variational head alone extends its fit along straight lines, and stays confident
# while it does: in the gap its epistemic term is about three times its value on the data.
# With random Fourier features in between, the same head fits the oscillations of the
# function better (the lowest test NLL of the three here) and its epistemic term in the
# gap is about eight times its value on the data, like the sparse GP's. The layer added
# one trained number, the lengthscale; its frequencies are fixed.
#
# Beyond the data the two differ. The sparse GP's spread keeps growing until it reaches
# its prior, about the spread of the targets. The spread of the random features levels
# off below it: a linear layer on 128 outputs has 128 directions of uncertainty, and the
# training rows have narrowed many of them. More outputs raise the plateau, and more rows
# lower it; with far more rows than outputs the spread is small everywhere. So use the
# random features for a better fit and honest uncertainty between clusters of data, and
# :class:`~kleros.layers.SparseGPRegressionNormal`, with its ``ood_score``, when the
# model must flag inputs far from everything it has seen
# (:ref:`sphx_glr_auto_examples_plot_sparse_gp_regression.py`).
#
# ``kleros.serving.export_onnx(model, x_train[:2], "model.onnx", summaries=("mean",
# "epistemic_stddev"))`` serves the model: the frequencies are constants of the graph,
# and nothing is drawn at prediction time.
