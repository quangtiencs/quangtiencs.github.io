"""
Epistemic uncertainty: a Bayesian last layer
============================================

A distribution head learns the noise of the data, the aleatoric uncertainty. It does not
know where it has seen no data: away from the training inputs its ``scale`` extrapolates
arbitrarily, narrow or wide. A Bayesian layer learns a posterior over its weights, and the
spread of the predictions across weight samples, the epistemic uncertainty, grows where the
data does not constrain the weights.

Both models below share the network and the :class:`~kleros.layers.IndependentNormal`
head. The Bayesian one replaces only its last :class:`torch.nn.Linear` layer, ``proj``, by
:class:`~kleros.layers.BayesianLinear` and trains with :class:`~kleros.losses.ELBOLoss`.
This is the cheapest Bayesian model, and at this data size (400 points) it works better
than making every layer Bayesian, whose mean-field posterior the prior pulls in until the
fit is too wide everywhere.
"""

# %%
# Two clusters of training data
# -----------------------------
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


def network(bayesian: bool) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(1)
    head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
    if bayesian:
        proj = kleros.layers.BayesianLinear(in_features=64, out_features=head.input_size)
    else:
        proj = nn.Linear(64, head.input_size)
    body = [nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()]
    return nn.Sequential(*body, proj, head), head


# %%
# Train with the NLL, and with the ELBO
# -------------------------------------
def fit(model: nn.Module, loss_fn: nn.Module, steps: int = 3000) -> nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


plain, plain_head = network(bayesian=False)
fit(plain, kleros.losses.NLLLoss(plain_head))
bayes, bayes_head = network(bayesian=True)
fit(bayes, kleros.losses.ELBOLoss(bayes_head, bayes, num_train=n))

# %%
# Predictive intervals and the spread across weight samples
# ---------------------------------------------------------
# The plain model's 90 % interval comes from its head. The Bayesian model draws 200 weight
# samples with :func:`kleros.infer.mc_predict`, then 20 targets from the head for each: the
# 90 % interval of the 4000 draws is that of the predictive distribution, and the standard
# deviation of ``loc`` across the weight samples measures the epistemic uncertainty.
with torch.no_grad():
    plain_lo, plain_hi = plain_head.quantiles(plain(x_grid), (0.05, 0.95)).unbind(-1)
    params = kleros.infer.mc_predict(bayes, x_grid, num_samples=200)
    draws = bayes_head.sample(params, (20,)).reshape(-1, len(x_grid), 1)
    bayes_lo, bayes_hi = draws.quantile(torch.tensor([0.05, 0.95]), dim=0)
    epistemic = params["loc"].std(0)[:, 0]

for label, where in regions.items():
    print(
        f"{label:16s} 90 % width: plain {float((plain_hi - plain_lo)[where].mean()):6.2f}, "
        f"Bayesian {float((bayes_hi - bayes_lo)[where].mean()):5.2f}; "
        f"epistemic std of loc {float(epistemic[where].mean()):.3f}"
    )

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, title, lo, hi in (
    (axes[0], "IndependentNormal head", plain_lo, plain_hi),
    (axes[1], "Bayesian last layer + the same head", bayes_lo, bayes_hi),
):
    ax.axvspan(-1.5, 1.5, color="0.93", zorder=0)
    ax.fill_between(x, lo[:, 0], hi[:, 0], alpha=0.3, label="90 % predictive interval")
    ax.plot(x, truth(x_grid)[:, 0], "k--", lw=1, label="true mean")
    ax.plot(x_train[:, 0], y_train[:, 0], ".", ms=2, color="0.4", label="training data")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("x")
    ax.set_ylim(-4, 4)
mean_loc = params["loc"].mean(0)[:, 0]
axes[1].fill_between(
    x, mean_loc - 2 * epistemic, mean_loc + 2 * epistemic, color="C3", alpha=0.35,
    label="loc ± 2 epistemic std",
)  # fmt: skip
axes[0].set_ylabel("y")
axes[0].legend(frameon=False, fontsize=7, loc="upper left")
axes[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()

# %%
# Near the data both models give the interval of the noise (width 0.50 and 0.55), and the
# weight samples agree. Away from it, the plain model's interval is whatever its ``scale``
# extrapolates to: 13 wide in the gap, and 0.10 beyond the data, where it is confidently
# wrong. The Bayesian model's weight samples disagree there instead: the epistemic spread
# of ``loc`` is 0.03 near the data, 0.21 in the gap and 0.36 beyond it, which marks the
# predictions that the data does not support. A mean-field posterior is known to
# understate this spread between clusters of data (the true mean leaves the band in the
# middle of the gap), so read it as a lower bound. In ``eval`` mode the Bayesian model is
# deterministic, its posterior mean, and exports as a plain network.
