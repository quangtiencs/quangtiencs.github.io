"""
Epistemic uncertainty without sampling: a variational last layer
=================================================================

:class:`~kleros.layers.BayesianLinear` gives epistemic uncertainty by sampling weights: the
predictions of many forward passes disagree where the data does not constrain the weights.
That costs one pass per sample, and an exported graph keeps only the posterior mean.

:class:`~kleros.layers.VariationalRegressionNormal` owns the last linear layer and
integrates over its Gaussian posterior in closed form. One forward pass returns the
predictive mean, the noise scale and the epistemic scale, training needs no weight samples,
and the exported graph serves the epistemic uncertainty. This example compares it with a
plain :class:`~kleros.layers.IndependentNormal` head and with a :class:`~kleros.layers.
BayesianLinear` last layer, on two clusters of data with a gap between them.
"""

# %%
# Two clusters of training data
# -----------------------------
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def truth(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(1.5 * x) + 0.3 * x


n = 400
x_train = torch.cat([torch.rand(n // 2, 1) * 2 - 3.5, torch.rand(n // 2, 1) * 2 + 1.5])
y_train = truth(x_train) + 0.15 * torch.randn(n, 1)
x_grid = torch.linspace(-5, 5, 401)[:, None]
x = x_grid[:, 0]
regions = {
    "near the data": (x.abs() > 1.5) & (x.abs() < 3.5),
    "in the gap": x.abs() < 1.5,
    "beyond the data": x.abs() > 3.5,
}


def body() -> list[nn.Module]:
    torch.manual_seed(1)
    return [nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()]


# %%
# Three models with the same body
# -------------------------------
# The plain and sampled models end in an :class:`~kleros.layers.IndependentNormal` head fed
# by ``proj``; the variational head replaces both ``proj`` and the head.
plain_head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
plain = nn.Sequential(*body(), nn.Linear(64, plain_head.input_size), plain_head)

sampled_head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
proj = kleros.layers.BayesianLinear(in_features=64, out_features=sampled_head.input_size)
sampled = nn.Sequential(*body(), proj, sampled_head)

head = kleros.layers.VariationalRegressionNormal(in_features=64, event_shape=1)
head.estimate_target_stats_(y_train)
variational = nn.Sequential(*body(), head)


def fit(model: nn.Module, loss_fn: nn.Module, steps: int = 3000) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    model.eval()
    return (time.perf_counter() - start) / steps * 1e3


ms = {
    "plain": fit(plain, kleros.losses.NLLLoss(plain_head)),
    "BayesianLinear": fit(sampled, kleros.losses.ELBOLoss(sampled_head, sampled, num_train=n)),
    "variational": fit(variational, kleros.losses.ELBOLoss(head, variational, num_train=n)),
}

# %%
# Predictive intervals and epistemic spread
# -----------------------------------------
# The sampled model needs :func:`kleros.infer.mc_predict` and draws; the variational head
# gives the 90 % interval in closed form, ``head.quantiles``, and the epistemic standard
# deviation directly.
with torch.no_grad():
    plain_lo, plain_hi = plain_head.quantiles(plain(x_grid), (0.05, 0.95)).unbind(-1)
    params = kleros.infer.mc_predict(sampled, x_grid, num_samples=200)
    draws = sampled_head.sample(params, (20,)).reshape(-1, len(x_grid), 1)
    sampled_lo, sampled_hi = draws.quantile(torch.tensor([0.05, 0.95]), dim=0)
    sampled_epistemic = params["loc"].std(0)[:, 0]
    p = variational(x_grid)
    var_lo, var_hi = head.quantiles(p, (0.05, 0.95)).unbind(-1)
    var_epistemic = head.epistemic_stddev(p)[:, 0]

print("milliseconds per training step:", {k: round(v, 2) for k, v in ms.items()})
for label, where in regions.items():
    print(
        f"{label:16s} 90 % width: plain {float((plain_hi - plain_lo)[where].mean()):6.2f}, "
        f"BayesianLinear {float((sampled_hi - sampled_lo)[where].mean()):5.2f}, "
        f"variational {float((var_hi - var_lo)[where].mean()):5.2f}; epistemic std: "
        f"{float(sampled_epistemic[where].mean()):.3f} and {float(var_epistemic[where].mean()):.3f}"
    )

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
panels = (
    (axes[0], "IndependentNormal head", plain_lo, plain_hi, None),
    (axes[1], "BayesianLinear + head (200 samples)", sampled_lo, sampled_hi, sampled_epistemic),
    (axes[2], "VariationalRegressionNormal (closed form)", var_lo, var_hi, var_epistemic),
)
for ax, title, lo, hi, epistemic in panels:
    ax.axvspan(-1.5, 1.5, color="0.93", zorder=0)
    ax.fill_between(x, lo[:, 0], hi[:, 0], alpha=0.3, label="90 % predictive interval")
    if epistemic is not None:
        mid = (lo[:, 0] + hi[:, 0]) / 2
        ax.fill_between(
            x, mid - 2 * epistemic, mid + 2 * epistemic, color="C3", alpha=0.35,
            label="± 2 epistemic std",
        )  # fmt: skip
    ax.plot(x, truth(x_grid)[:, 0], "k--", lw=1, label="true mean")
    ax.plot(x_train[:, 0], y_train[:, 0], ".", ms=2, color="0.4", label="training data")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylim(-4, 4)
axes[0].set_ylabel("y")
for ax in axes:
    ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()

# %%
# Serving the epistemic uncertainty
# ---------------------------------
# The variational head is deterministic, so its exported graph computes the same three
# outputs as eager mode, with no sampling and no repeated passes. Export it with
# ``kleros.serving.export_onnx(variational, x_grid[:2], "model.onnx",
# summaries=("mean", "noise_stddev", "epistemic_stddev"))``; the sampled model's graph keeps
# only its posterior mean.
#
# Near the data the three models agree on the noise (90 % width 0.50 to 0.53). Away from it
# the plain head's interval is whatever its ``scale`` extrapolates to: 0.01 wide in the gap
# and 0.08 beyond the data, confidently wrong. Both Bayesian last layers widen beyond the
# data (0.74 and 0.88). In the gap the variational head widens less (0.63) than the sampled
# one (1.81): its epistemic spread measures how far the features are from the training
# features, and this network's features interpolate the gap almost linearly. Distance-aware
# features (spectral layers, :class:`~kleros.layers.RandomFourierFeatures`) widen it
# there; :ref:`sphx_glr_auto_examples_plot_random_fourier_features.py` shows the effect
# and the matching ``prior_scale``.
#
# A training step costs somewhat more than with the sampled layer (the printed times),
# because of the dense 65 x 65 covariance; a prediction costs one pass instead of 200,
# without sampling noise, and the exported graph serves the epistemic uncertainty.
