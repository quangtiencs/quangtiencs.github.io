"""
Certified robustness with almost-orthogonal layers
==================================================

A change of an input too small for a person to notice can flip the prediction of a
classifier. Such changes are found by an *attack*, a search for the change that hurts
the prediction most. When an attack finds none, that is reassuring, but it proves
nothing: a stronger attack might succeed. This example shows how to get a
**guarantee** instead: for each input, a radius within which no change at all, found
or not, can flip the prediction.

The idea is a speed limit. The **Lipschitz constant** :math:`L` of a network bounds how
fast its outputs can change: moving the input by a distance :math:`d` moves the outputs
by at most :math:`L d`. The network predicts the class of its largest logit, and the
**margin** :math:`m` is how far that logit is ahead of the next one. To flip the
prediction, a change of the input must close that gap, and the gap between two logits
moves by at most :math:`\\sqrt 2 \\, L` times the size of the change [2]_. So no change
of Euclidean norm below

.. math::

    r = \\frac{m}{\\sqrt 2 \\, L}

can flip the prediction. This **certified radius** costs one forward pass. It is only
as good as the bound :math:`L`: a bound far above the true constant certifies almost
nothing.

For an ordinary network, a valid bound is the product of how much each layer can
stretch its input at most (the spectral norms of its weights), and it is usually far
too large. :class:`~kleros.layers.AOLLinear`, :class:`~kleros.layers.AOLConv1d` and
:class:`~kleros.layers.AOLConv2d` have a Lipschitz constant of at most ``coeff`` by
construction [1]_, so a network of them with 1-Lipschitz activations has a known
bound :math:`L`, the product of its ``coeff``. Below, such a network classifies the two
moons next to a network of :class:`torch.nn.Linear` layers of the same shape. A
convolutional network of :class:`~kleros.layers.AOLConv1d` layers then certifies
sequences of every length after training on one.
"""

# %%
# Two networks of the same shape
# ------------------------------
# Both networks have four hidden layers of 64 units and a
# :class:`~kleros.layers.IndependentCategorical` head, trained by maximum likelihood.
# Their activation is MaxMin [3]_, which sorts each pair of units, as in the paper of
# the AOL layers: it is 1-Lipschitz, like ReLU, but it keeps the norm of its input,
# where ReLU sets about half of the units to zero. The ``coeff`` of the last layer of
# the AOL network sets :math:`L`; the hidden layers keep the default of 1.
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros


def moons(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaved half circles with noise of standard deviation 0.1."""
    t = torch.rand(n) * math.pi
    y = torch.randint(0, 2, (n,))
    upper = torch.stack([torch.cos(t), torch.sin(t)], 1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], 1)
    x = torch.where(y[:, None] == 1, lower, upper) + 0.1 * torch.randn(n, 2)
    return x - torch.tensor([0.5, 0.25]), y


class MaxMin(nn.Module):
    """Sort each pair of channels: a 1-Lipschitz activation that keeps the norm."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, dim=1)
        return torch.cat([torch.maximum(a, b), torch.minimum(a, b)], 1)


# One head serves every network below: it has no weights to train.
head = kleros.layers.IndependentCategorical(num_categories=2)


def mlp(aol: bool, coeff: float = 1.0, width: int = 64) -> nn.Sequential:
    sizes = [2, width, width, width, width]
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
        if aol:
            layers.append(kleros.layers.AOLLinear(in_features=n_in, out_features=n_out))
        else:
            layers.append(nn.Linear(n_in, n_out))
        layers.append(MaxMin())
    if aol:
        proj = kleros.layers.AOLLinear(in_features=width, out_features=head.input_size, coeff=coeff)
    else:
        proj = nn.Linear(width, head.input_size)
    return nn.Sequential(*layers, proj, head)


def fit(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float):
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        batch = torch.randint(0, len(y), (128,))
        loss = loss_fn(model(x[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def margin(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Logit of class ``y`` minus the largest other logit: positive when correct."""
    logits = model(x)["logits"]
    rows = torch.arange(len(y))
    others = logits.clone()
    others[rows, y] = -math.inf
    return logits[rows, y] - others.max(1).values


def lipschitz_bound(model: nn.Sequential) -> float:
    """The product of the spectral norms of the plain linear layers: a valid bound."""
    norms = [
        torch.linalg.matrix_norm(m.weight.detach(), 2) for m in model if isinstance(m, nn.Linear)
    ]
    return float(torch.stack(norms).prod())


def attacked_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> float:
    """Accuracy under projected gradient descent on the margin, in a ball of radius ``eps``.

    An attack can only overestimate the accuracy that survives every change of norm
    ``eps``: the certified accuracy must stay below it.
    """
    steps = 20
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        (grad,) = torch.autograd.grad(margin(model, x + delta, y).sum(), delta)
        with torch.no_grad():
            norm = grad.flatten(1).norm(dim=1).clamp_min(1e-12)
            delta -= 2.5 * eps / steps * grad / norm.view(-1, *[1] * (x.dim() - 1))
            size = delta.flatten(1).norm(dim=1).view(-1, *[1] * (x.dim() - 1))
            delta *= (eps / size.clamp_min(1e-12)).clamp(max=1)
    with torch.no_grad():
        return float((margin(model, x + delta, y) > 0).double().mean())


torch.manual_seed(0)
x_train, y_train = moons(1000)
x_test, y_test = moons(500)

coeffs = (1.0, 4.0, 16.0)
aol_models = {}
for coeff in coeffs:
    torch.manual_seed(0)
    aol_models[coeff] = fit(mlp(True, coeff), x_train, y_train, steps=2000, lr=1e-3)
torch.manual_seed(0)
plain = fit(mlp(False), x_train, y_train, steps=2000, lr=1e-3)
plain_bound = lipschitz_bound(plain)
print(f"nn.Linear network: product of the spectral norms {plain_bound:.0f}")

# %%
# Certified radius over the plane
# -------------------------------
# For every point of a grid, the radius within which the predicted class is certified:
# the margin of the predicted class divided by :math:`\sqrt 2 \, L`, with :math:`L` a
# bound on the Lipschitz constant. For the AOL network with ``coeff=4``, :math:`L = 4`
# by construction. For the plain network, :math:`L` is the product of the spectral
# norms above. Either true constant can be smaller, but nothing short of a search over
# the input space says by how much.
axis = torch.linspace(-2, 2, 161)
grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)


def certified_radius(model: nn.Module, x: torch.Tensor, bound: float) -> torch.Tensor:
    with torch.no_grad():
        top2 = model(x)["logits"].topk(2, dim=1).values
    return (top2[:, 0] - top2[:, 1]) / (math.sqrt(2) * bound)


fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for ax, model, bound, name in [
    (axes[0], aol_models[4.0], 4.0, "AOLLinear, coeff=4: L <= 4"),
    (axes[1], plain, plain_bound, f"nn.Linear: L <= {plain_bound:.0f}"),
]:
    radius = certified_radius(model, grid, bound).reshape(161, 161)
    with torch.no_grad():
        logits = model(grid)["logits"]
    boundary = (logits[:, 1] - logits[:, 0]).reshape(161, 161)
    image = ax.contourf(axis, axis, radius, levels=torch.linspace(0, 0.6, 13), extend="max")
    ax.contour(axis, axis, boundary, levels=[0.0], colors="white", linewidths=1.0)
    ax.scatter(*x_train.T, s=2, c=y_train, cmap="coolwarm", alpha=0.6)
    ax.set_title(name)
    ax.set_aspect("equal")
fig.colorbar(image, ax=axes, label="certified radius")
plt.show()

# %%
# Certified and attacked accuracy
# -------------------------------
# The certified accuracy at :math:`\varepsilon` is the share of test points that are
# classified correctly with a certified radius of at least :math:`\varepsilon`. The
# attacked accuracy is what survives a gradient attack of size :math:`\varepsilon`: an
# upper bound on the true robust accuracy, as the certified accuracy is a lower bound.
# The true value lies between the two.
eps_grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]


def certified_accuracy(model: nn.Module, bound: float, eps: float) -> float:
    with torch.no_grad():
        radius = margin(model, x_test, y_test) / (math.sqrt(2) * bound)
    return float((radius > 0).logical_and(radius >= eps).double().mean())


fig, ax = plt.subplots(figsize=(6, 4))
curves = [(f"AOLLinear, coeff={c:g}", aol_models[c], c) for c in coeffs]
curves.append(("nn.Linear", plain, plain_bound))
for (name, model, bound), color in zip(curves, ["C0", "C1", "C2", "C3"], strict=True):
    certified = [certified_accuracy(model, bound, e) for e in eps_grid]
    attacked = [attacked_accuracy(model, x_test, y_test, e) for e in eps_grid]
    ax.plot(eps_grid, certified, "-o", color=color, label=f"{name}, certified")
    ax.plot(eps_grid, attacked, "--", color=color, label=f"{name}, attacked")
    with torch.no_grad():
        confidence = float(head.probs(model(x_test)).max(-1).values.mean())
    print(
        f"{name:22s} clean {certified[0]:.3f}  mean max prob {confidence:.3f}  "
        f"certified at 0.2 {certified[4]:.3f}  attacked at 0.2 {attacked[4]:.3f}"
    )
ax.set_xlabel("size of the change, $\\varepsilon$ (Euclidean norm)")
ax.set_ylabel("accuracy on test points")
ax.legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
# Convolutions on sequences of any length
# ---------------------------------------
# The bound of :class:`~kleros.layers.AOLConv1d` holds on inputs of every length, so a
# convolutional network trained on one length certifies the others. Each sequence below
# is a noisy sine wave, the class its frequency band. The network has three AOL
# convolutions, MaxMin, a maximum over time (1-Lipschitz) and an
# :class:`~kleros.layers.AOLLinear` with ``coeff=4``; it trains on sequences of 64
# steps and is tested on 32 to 512.


def waves(n: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.randint(0, 2, (n,))
    frequency = torch.where(y == 1, 0.12, 0.06) * (1 + 0.15 * torch.randn(n))
    phase = 2 * math.pi * torch.rand(n, 1)
    t = torch.arange(length)
    x = torch.sin(2 * math.pi * frequency[:, None] * t + phase) + 0.5 * torch.randn(n, length)
    return x[:, None], y


class MaxOverTime(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.amax(-1)


def conv(n_in: int, n_out: int) -> kleros.layers.AOLConv1d:
    return kleros.layers.AOLConv1d(in_channels=n_in, out_channels=n_out, kernel_size=9, padding=4)


torch.manual_seed(0)
seq_model = nn.Sequential(
    conv(1, 16),
    MaxMin(),
    conv(16, 16),
    MaxMin(),
    conv(16, 16),
    MaxMin(),
    MaxOverTime(),
    kleros.layers.AOLLinear(in_features=16, out_features=head.input_size, coeff=4.0),
    head,
)
x_waves, y_waves = waves(2000, 64)
fit(seq_model, x_waves, y_waves, steps=800, lr=3e-3)

lengths = [32, 64, 128, 256, 512]
eps_seq = 0.5
rows = []
for length in lengths:
    x, y = waves(500, length)
    with torch.no_grad():
        radius = margin(seq_model, x, y) / (math.sqrt(2) * 4.0)
    rows.append(
        (
            float((radius > 0).double().mean()),
            float((radius >= eps_seq).double().mean()),
            attacked_accuracy(seq_model, x, y, eps_seq),
        )
    )
    print(
        f"length {length:3d}: clean {rows[-1][0]:.3f}, certified {rows[-1][1]:.3f}, "
        f"attacked {rows[-1][2]:.3f} at eps={eps_seq}"
    )


def operator_norm(layer: kleros.layers.AOLConv1d, length: int, steps: int = 200) -> float:
    """Largest singular value of the convolution on one length, by power iteration.

    The linear part of the layer is ``A x = layer(x) - layer(0)``; autograd gives its
    adjoint, so each step computes ``Aᵀ A v`` from the layer itself.
    """
    v = torch.randn(1, layer.in_channels, length)
    offset = layer(torch.zeros_like(v)).detach()  # the bias
    for _ in range(steps):
        x = (v / v.norm()).requires_grad_()
        u = layer(x) - offset
        (v,) = torch.autograd.grad(u, x, grad_outputs=u.detach())
    return float(v.norm().sqrt())


norms = [operator_norm(m, 256) for m in seq_model if isinstance(m, kleros.layers.AOLConv1d)]
print(
    "operator norms of the trained convolutions:",
    [round(n, 3) for n in norms],
    f"product {math.prod(norms):.2f}",
)

fig, ax = plt.subplots(figsize=(5.5, 3.6))
for column, label, style in [(0, "clean", ":"), (2, "attacked", "--"), (1, "certified", "-o")]:
    ax.plot(lengths, [r[column] for r in rows], style, label=label)
ax.axvline(64, color="grey", linewidth=0.8)
ax.text(66, 0.05, "training length", color="grey", fontsize=8)
ax.set_xscale("log", base=2)
ax.set_xticks(lengths, [str(n) for n in lengths])
ax.set_ylim(0, 1.02)
ax.set_xlabel("length of the test sequences")
ax.set_ylabel(f"accuracy, $\\varepsilon$ = {eps_seq}")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# What changed
# ------------
# With :class:`~kleros.layers.AOLLinear` layers the certificate is almost the whole
# truth. At :math:`\varepsilon = 0.2`, the network with ``coeff=4`` is certified on
# 91.8 % of the test points, and the attack still fails on 92.0 %. The true robust
# accuracy lies between the two. The certificate, from one forward pass, is within 0.2
# points of what the attack leaves. The plain network is nearly as robust in practice
# (the attack fails on 89.6 %), but the product of its spectral norms, 113, is so loose
# that it certifies nothing at 0.2. Its true robust accuracy lies anywhere between 0
# and 89.6 %.
#
# The ``coeff`` of the last layer is the bound :math:`L` of the network, since the
# hidden layers keep ``coeff=1``. It trades
# accuracy and confident probabilities against the size of the certificates. With
# ``coeff=1`` the logits of two close points of different classes cannot differ much:
# the network reaches 88.2 % accuracy and its probabilities stay near 0.7 on average.
# With ``coeff=16`` it is always right and its probabilities average 0.99, but its
# certificates shrink faster with :math:`\varepsilon`, and they leave a wider gap to
# the attack. ``coeff=4`` gives up 2 points of accuracy and keeps the largest
# certified accuracy from :math:`\varepsilon = 0.2` on. The bound :math:`L` depends
# only on the product of all the ``coeff``; how a split of the same product between
# the layers changes the trained network is not compared here.
#
# The convolutional network trained on sequences of 64 steps certifies sequences of
# every length, with the same constant. The certificate stays below the attacked
# accuracy at every length, as a lower bound must. It is looser than for the fully
# connected network: 86 % certified against 97 % attacked at length 256. Part of the
# gap is the bound of the layers: power iteration on the trained convolutions gives
# operator norms of 0.995, 0.947 and 0.942, whose product, 0.89, is already about a
# tenth below the bound of 1 that the certificate uses. The rest comes from composing the layers,
# since the product of their constants bounds that of the network but need not be close
# to it, or from the attack, which may miss the worst change.

# %%
# References
# ----------
#
# .. [1] Prach, B. and Lampert, C. H. (2022). Almost-orthogonal layers for efficient
#    general-purpose Lipschitz networks. ECCV. :arxiv:`2208.03160`
# .. [2] Tsuzuku, Y., Sato, I. and Sugiyama, M. (2018). Lipschitz-margin training:
#    scalable certification of perturbation invariance for deep neural networks.
#    NeurIPS. :arxiv:`1802.04034`
# .. [3] Anil, C., Lucas, J. and Grosse, R. (2019). Sorting out Lipschitz function
#    approximation. ICML. :arxiv:`1811.05381`
