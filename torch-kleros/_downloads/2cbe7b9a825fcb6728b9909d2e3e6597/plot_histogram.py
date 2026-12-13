"""
Targets that move: a histogram head against a normal head
=========================================================

Some targets are computed from the model's own predictions, so they move as the model
learns, and they carry noise. Here the model learns the solution of the fixed-point
equation

.. math::

    V(x) = \\mathbb{E}\\left[r(x) + \\gamma V(x')\\right],
    \\qquad x' = (x + 0.13 + 0.02\\,\\varepsilon) \\bmod 1,

from noisy samples :math:`y = r + \\gamma\\, \\hat V(x')`, where :math:`\\hat V` is the
mean predicted by a copy of the model refreshed every 50 steps.
:class:`~kleros.layers.IndependentHistogram` trains as a classifier over fixed bins, with
bounded gradients, and learns :math:`V` more accurately than
:class:`~kleros.layers.IndependentNormal` here. With heavy-tailed noise, the bounds
matter: ``bounds="auto"`` spans the extreme targets, and
``estimate_target_stats_(y, robust=True)``, which sets them at quantiles of the targets,
works better.
"""

# %%
# The equation and its exact solution
# -----------------------------------
import copy
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

GAMMA, SHIFT, SPREAD = 0.97, 0.13, 0.02
grid = (torch.arange(400, dtype=torch.float64) + 0.5) / 400


def mean_r(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2 * math.pi * x) + 0.5 * torch.cos(4 * math.pi * x)


def sample_r(x: torch.Tensor, heavy: bool, g: torch.Generator) -> torch.Tensor:
    z = torch.randn(x.shape, generator=g)
    if heavy:  # Student's t with 3 degrees of freedom
        chi2 = torch.randn((*x.shape, 3), generator=g).pow(2).sum(-1)
        return mean_r(x) + 0.3 * z / torch.sqrt(chi2 / 3)
    return mean_r(x) + 0.5 * z


def next_x(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    return torch.remainder(x + SHIFT + SPREAD * torch.randn(x.shape, generator=g), 1.0)


# The exact V solves (I - gamma P) V = E[r] on the grid, P the transition kernel.
d = torch.remainder(grid[None, :] - grid[:, None] - SHIFT + 0.5, 1.0) - 0.5
kernel = torch.exp(-0.5 * (d / SPREAD) ** 2)
kernel = kernel / kernel.sum(1, keepdim=True)
v_exact = torch.linalg.solve(torch.eye(400, dtype=torch.float64) - GAMMA * kernel, mean_r(grid))


def v_at(x: torch.Tensor) -> torch.Tensor:
    t = x.double() * 400 - 0.5
    i = torch.floor(t)
    w = t - i
    lo, hi = torch.remainder(i, 400).long(), torch.remainder(i + 1, 400).long()
    return ((1 - w) * v_exact[lo] + w * v_exact[hi]).float()


def features(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.sin(2 * math.pi * x), torch.cos(2 * math.pi * x)], -1)


# %%
# Training on targets computed by the model
# -----------------------------------------
# Every head gets its statistics from the same 4000 targets computed with the exact V:
# the standardisation of the normal head, the bounds of the histogram heads.
# ``robust=True`` sets the bounds at the 0.5 % and 99.5 % quantiles of the targets: the
# rarest targets lie outside, training clamps them to the nearest bound, and the loss
# warns once with their number.
def fit(head: kleros.layers.DistributionHead, heavy: bool, steps: int = 3000):
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(2, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    copy_of_model = copy.deepcopy(model).eval()
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    errors = []
    for step in range(1, steps + 1):
        x = torch.rand(256, 1, generator=g)
        with torch.no_grad():
            y = sample_r(x, heavy, g) + GAMMA * head.mean(copy_of_model(features(next_x(x, g))))
        optimizer.zero_grad()
        loss_fn(model(features(x)), y).backward()
        optimizer.step()
        if step % 50 == 0:
            copy_of_model.load_state_dict(model.state_dict())
            with torch.no_grad():
                pred = head.mean(model(features(grid[:, None].float())))[:, 0].double()
            errors.append(float(torch.sqrt(((pred - v_exact) ** 2).mean())))
    return model, errors


def heads(heavy: bool) -> dict[str, kleros.layers.DistributionHead]:
    g = torch.Generator().manual_seed(1)
    x = torch.rand(4000, 1, generator=g)
    y = sample_r(x, heavy, g) + GAMMA * v_at(next_x(x, g))
    normal = kleros.layers.IndependentNormal(event_shape=1)
    normal.estimate_target_stats_(y)
    auto = kleros.layers.IndependentHistogram(bounds="auto", event_shape=1)
    auto.estimate_target_stats_(y)
    out = {"IndependentNormal": normal, 'IndependentHistogram, bounds="auto"': auto}
    if heavy:
        robust = kleros.layers.IndependentHistogram(bounds="auto", event_shape=1)
        robust.estimate_target_stats_(y, robust=True)
        out['IndependentHistogram, bounds="auto", robust=True'] = robust
    return out


results = {}
for heavy in (False, True):
    for name, head in heads(heavy).items():
        model, errors = fit(head, heavy)
        results[heavy, name] = (head, model, errors)
        print(f"{'heavy' if heavy else 'Gaussian':8} noise  {name:50} RMSE {errors[-1]:.3f}")

# %%
# Error against the exact solution
# --------------------------------
# With Gaussian noise the histogram head is more accurate at every step. With
# heavy-tailed noise, ``bounds="auto"`` spreads the 64 bins over the rare extreme
# targets and learns slowly; ``robust=True`` fixes it. Neither head
# diverges: the difference is accuracy, not stability.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, heavy in zip(axes, (False, True), strict=True):
    for (h, name), (_, _, errors) in results.items():
        if h == heavy:
            ax.plot(range(50, 50 * len(errors) + 1, 50), errors, label=name)
    ax.set_yscale("log")
    ax.set_title(f"{'Heavy-tailed' if heavy else 'Gaussian'} noise")
    ax.set_xlabel("step")
axes[0].set_ylabel("RMSE of the mean against the exact V")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# The learned solution
# --------------------
# The predicted mean against the exact V with Gaussian noise, and the 90 % interval of
# the histogram head: the spread of the targets, which includes the noise of r.
fig, ax = plt.subplots(figsize=(6, 3.6))
x_plot = grid[:, None].float()
ax.plot(grid, v_exact, color="black", lw=2, label="exact V")
with torch.no_grad():
    for name in ("IndependentNormal", 'IndependentHistogram, bounds="auto"'):
        head, model, _ = results[False, name]
        params = model(features(x_plot))
        ax.plot(grid, head.mean(params)[:, 0], label=name)
    q = head.quantiles(params, (0.05, 0.95))[:, 0]
ax.fill_between(grid, q[:, 0], q[:, 1], alpha=0.2, label="histogram, 90 % interval")
ax.set_xlabel("x")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
