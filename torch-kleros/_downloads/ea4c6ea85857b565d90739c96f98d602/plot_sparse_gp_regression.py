"""
Out-of-distribution scores for regression: a sparse GP last layer
=================================================================

A regression model is asked about inputs it has never seen: between two clusters of
training data, or far beyond them. Its prediction there is a guess, and a downstream user
needs to know. :class:`~kleros.layers.SparseGPRegressionNormal` replaces the last layer by
a Gaussian process on the features. Its epistemic uncertainty grows with the distance
from the training features in every direction, and it serves an ``ood_score`` in
``[0, 1]`` from the same forward pass: 0 on the data, 1 where only the prior remains.

Both models below share a residual backbone of
:class:`~kleros.layers.SpectralLinear` layers, which keeps distances between inputs in
the features. One ends in :class:`~kleros.layers.VariationalRegressionNormal`, a
Bayesian linear last layer; the other in the sparse GP head. The data is the toy task of
DUE (van Amersfoort et al., 2021): a sum of cosines observed in two clusters.
"""

# %%
# Two clusters of data
# --------------------
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import kleros

rng = np.random.RandomState(2)  # the function of DUE's toy_regression notebook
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
x_val = inputs(1000)  # held-out data for the reference of ood_rank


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
# Training
# --------
# The sparse GP head needs one step more than the variational head: its inducing points
# start at the features of training inputs, through ``init_inducing_``. Both train with
# :class:`~kleros.losses.ELBOLoss`, which adds the KL divergence of the head's posterior.


def train(gp: bool) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(1)
    body = backbone()
    if gp:
        head = kleros.layers.SparseGPRegressionNormal(
            in_features=128, event_shape=1, num_inducing=20
        )
        with torch.no_grad():
            head.init_inducing_(body(x_train))
    else:
        head = kleros.layers.VariationalRegressionNormal(in_features=128, event_shape=1)
    head.estimate_target_stats_(y_train)
    model = nn.Sequential(body, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3000):
        batch = torch.randint(0, len(y_train), (128,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    if gp:
        with torch.no_grad():
            head.estimate_ood_reference_(body(x_val))
    return model.eval(), head


models = {"variational": train(gp=False), "sparse GP": train(gp=True)}

# %%
# Predictions and scores
# ----------------------
# The bands are the 90 % predictive intervals; the lower panel is the epistemic standard
# deviation for the variational head and the ``ood_score`` for the GP head.
fig, axes = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True, height_ratios=(2, 1))
x = x_grid[:, 0]
for col, (name, (model, head)) in enumerate(models.items()):
    with torch.no_grad():
        p = model(x_grid)
        band = head.quantiles(p, (0.05, 0.95))[:, 0]
        score = head.ood_score(p) if name == "sparse GP" else head.epistemic_stddev(p)[:, 0]
    ax = axes[0, col]
    ax.fill_between(x, band[:, 0], band[:, 1], alpha=0.3, label="90 % interval")
    ax.plot(x, head.mean(p)[:, 0].detach(), label="mean")
    ax.plot(x, truth(x_grid)[:, 0], "k--", lw=0.8, label="truth")
    ax.scatter(x_train[:, 0], y_train[:, 0], s=2, c="k", alpha=0.3)
    ax.set_ylim(-12, 12)
    ax.set_title(name)
    axes[1, col].plot(x, score)
    axes[1, col].set_ylabel("ood_score" if name == "sparse GP" else "epistemic stddev")
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Accuracy and scores
# -------------------
# The test negative log likelihood (NLL, lower is better), the median score in each
# region, and the area under the ROC curve (AUROC) of the score for telling test inputs
# near the data from inputs in the gap and beyond it.


def auroc(familiar: torch.Tensor, unfamiliar: torch.Tensor) -> float:
    return float((unfamiliar[:, None] > familiar[None, :]).double().mean())


for name, (model, head) in models.items():
    with torch.no_grad():
        scores = {}
        for region, xs in regions.items():
            p = model(xs)
            s = head.ood_score(p) if name == "sparse GP" else head.epistemic_stddev(p)[:, 0]
            scores[region] = s
        nll = float(-head.log_prob(model(x_test), y_test).mean())
    medians = {r: f"{float(s.median()):.3g}" for r, s in scores.items()}
    near = scores["near the data"]
    print(
        f"{name}: test NLL {nll:.3f}; median {medians}; AUROC gap "
        f"{auroc(near, scores['in the gap']):.3f}, beyond "
        f"{auroc(near, scores['beyond the data']):.3f}"
    )

# %%
# What the GP head adds
# ---------------------
# On this task both scores rank every input in the gap and beyond the data above the
# test inputs (AUROC 1), because the spectral backbone keeps the gap apart in the
# features. They differ in how far apart. The variational head's epistemic term is a
# distance from one ellipsoid around all the training features: in the gap it is about
# three times its value on the data. The GP head's kernel measures the distance to the
# nearest inducing points, so its score in the gap is tens of times its value on the
# data, and it reaches 1, the prior, beyond the data, where the interval widens to the
# prior's. Its test NLL is also lower, because the GP fits the oscillations of the
# function where the linear last layer smooths them.
#
# Compare raw scores within one model only: their scale depends on the learned
# lengthscale. ``ood_rank`` ranks the score among held-out validation inputs, so its
# thresholds transfer: ``ood_rank > 0.99`` flags the inputs more unfamiliar than 99 % of
# them.
model, head = models["sparse GP"]
with torch.no_grad():
    flagged = {
        region: float((head.ood_rank(model(xs)) > 0.99).float().mean())
        for region, xs in regions.items()
    }
print("share with ood_rank > 0.99:", {r: f"{v:.3f}" for r, v in flagged.items()})

# %%
# ``kleros.serving.export_onnx(model, x[:2], "model.onnx", summaries=("mean",
# "ood_rank"))`` serves the rank next to the prediction, with no sampling and no
# repeated passes.
