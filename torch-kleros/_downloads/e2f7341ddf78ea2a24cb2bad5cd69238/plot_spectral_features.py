"""
Distance-aware features with spectral layers
============================================

A classifier needs its features to separate the classes, nothing more. Training is free
to stretch some input directions and to shrink others, in particular the directions the
label does not depend on. Inputs that differ only along those directions then get nearly
the same features: the network cannot tell them apart, and a score computed from the
features cannot flag them as unfamiliar. This is feature collapse.

Spectral layers bound how far each layer stretches distances; in residual blocks
``x + f(x)`` with ``coeff < 1``, they also bound how far it shrinks them. Below, two
residual networks of the same shape train on the same task: one with
:class:`torch.nn.Linear`, one with :class:`~kleros.layers.SpectralLinear`. Both score each
input by the distance of its features to the nearest training feature, the simplest form
of the score that a distance-aware head computes.
"""

# %%
# Two residual networks
# ---------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros


def moons(n: int, extra: int = 0, shift: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaved half circles, plus ``extra`` dims of small noise that ``y`` ignores."""
    t = torch.rand(n) * math.pi
    y = torch.randint(0, 2, (n,))
    upper = torch.stack([torch.cos(t), torch.sin(t)], 1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)
    x = torch.where(y[:, None] == 1, lower, upper) + 0.1 * torch.randn(n, 2)
    x = x - torch.tensor([0.5, 0.25])
    noise = 0.1 * torch.randn(n, extra)
    noise[:, :1] += shift  # moves the inputs along a direction the label does not use
    return torch.cat([x, noise], 1), y


class Block(nn.Module):
    def __init__(self, width: int, spectral: bool) -> None:
        super().__init__()
        if spectral:
            self.linear = kleros.layers.SpectralLinear(
                in_features=width, out_features=width, coeff=0.95
            )
        else:
            self.linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.linear(x))


def train(x: torch.Tensor, y: torch.Tensor, spectral: bool, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    width = 128
    if spectral:
        first = kleros.layers.SpectralLinear(in_features=x.shape[1], out_features=width, coeff=0.95)
    else:
        first = nn.Linear(x.shape[1], width)
    backbone = nn.Sequential(first, *[Block(width, spectral) for _ in range(4)])
    classifier = nn.Linear(width, 2)
    params = [*backbone.parameters(), *classifier.parameters()]
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    for _ in range(2000):
        batch = torch.randint(0, len(y), (128,))
        loss = F.cross_entropy(classifier(backbone(x[batch])), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return backbone.eval()


def feature_distance(backbone: nn.Module, x: torch.Tensor, x_train: torch.Tensor):
    """Distance of each input's features to the nearest training feature."""
    with torch.no_grad():
        return torch.cdist(backbone(x), backbone(x_train)).min(1).values


def auroc(familiar: torch.Tensor, unfamiliar: torch.Tensor) -> float:
    """Probability that an unfamiliar input scores higher than a familiar one."""
    return float((unfamiliar[:, None] > familiar[None, :]).double().mean())


# %%
# Does the feature distance follow the input distance?
# ----------------------------------------------------
# On the two moons, each point of a grid gets its distance to the nearest training input
# and its feature distance, scaled by the median feature distance of test points. A
# distance-aware backbone keeps the two in step: the farther from the data, the higher
# the score, in every direction.
torch.manual_seed(0)
x_train, y_train = moons(1000)
x_test, _ = moons(500)
axis = torch.linspace(-4, 4, 121)
grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
input_distance = torch.cdist(grid, x_train).min(1).values

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
axes[0].contourf(axis, axis, input_distance.reshape(121, 121), levels=20)
axes[0].set_title("distance to the training inputs")
for ax, spectral in zip(axes[1:], (False, True), strict=True):
    backbone = train(x_train, y_train, spectral)
    score = feature_distance(backbone, grid, x_train)
    score = score / feature_distance(backbone, x_test, x_train).median()
    r = torch.corrcoef(torch.stack([input_distance, score]))[0, 1]
    ax.contourf(axis, axis, score.reshape(121, 121), levels=20)
    name = "SpectralLinear" if spectral else "nn.Linear"
    ax.set_title(f"feature distance, {name}\ncorrelation with input distance {r:.2f}")
    print(f"{name}: correlation {r:.2f}")
for ax in axes:
    ax.scatter(*x_train[:, :2].T, s=1, c="white", alpha=0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()

# %%
# Directions the label ignores
# ----------------------------
# Now each input has 8 more dims of small noise (standard deviation 0.1) that the label
# does not depend on. Unfamiliar inputs are test points shifted along one of them. The
# area under the ROC curve (AUROC) measures how well the feature distance separates them
# from unshifted test points: 0.5 is chance, 1 is perfect. Three seeds per backbone.
shifts = (0.25, 0.5, 1.0, 2.0)
results: dict[str, torch.Tensor] = {}
for spectral in (False, True):
    name = "SpectralLinear" if spectral else "nn.Linear"
    scores = []
    for seed in range(3):
        torch.manual_seed(seed)
        x_train, y_train = moons(1000, extra=8)
        x_test, _ = moons(500, extra=8)
        backbone = train(x_train, y_train, spectral, seed)
        familiar = feature_distance(backbone, x_test, x_train)
        scores.append(
            [
                auroc(familiar, feature_distance(backbone, moons(500, 8, s)[0], x_train))
                for s in shifts
            ]
        )
    results[name] = torch.tensor(scores)
    print(name, "AUROC by shift:", [round(float(a), 3) for a in results[name].mean(0)])

fig, ax = plt.subplots(figsize=(5, 3.4))
for name, scores in results.items():
    ax.errorbar(shifts, scores.mean(0), yerr=scores.std(0), marker="o", capsize=3, label=name)
ax.set_xscale("log")
ax.set_xticks(shifts, [str(s) for s in shifts])
ax.minorticks_off()
ax.set_xlabel("shift along an ignored direction")
ax.set_ylabel("AUROC of the feature distance")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# What changed
# ------------
# Both backbones classify the moons almost perfectly; they differ in what their features
# keep of the input. Without spectral layers, training stretches the directions that
# separate the classes and shrinks others: in the first figure the plain network's score
# stays low along a band that leaves the data, and its correlation with the input
# distance is 0.85. With :class:`~kleros.layers.SpectralLinear` (``coeff=0.95``) every
# residual block keeps distances within a factor of 0.05 to 1.95, and the correlation is
# 0.94. Along an ignored direction, a shift of 0.5 (five times the noise) reaches an AUROC
# of 0.90 instead of 0.85, and a shift of 1 reaches 0.998 instead of 0.98. Large shifts
# are caught by both; the gain is on the subtle ones. This is a small fully connected
# network on a 10-dim input; how large the gain is depends on the task and the network.
#
# Spectral layers cost little (here about 1.4 times the training time of the plain
# network, mostly power iteration on small layers) and nothing in ``eval`` mode beyond one
# matrix-vector product per layer. They give no uncertainty on their own: they keep the
# features informative for a head whose uncertainty grows with the distance from the
# training features.
