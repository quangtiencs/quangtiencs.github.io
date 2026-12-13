"""
TabM: an ensemble of predictive distributions from one model
=============================================================

A network with a distribution head learns the noise of the data (aleatoric uncertainty),
but it is as confident far from the training data as near it. An ensemble adds what the
members disagree on (epistemic uncertainty): they agree where the data was dense and
differ where it was not. :class:`~kleros.layers.TabMBackbone` packs an ensemble of MLPs
into one module whose members share most of their weights, so the ensemble trains and
serves in one forward pass.

Below, a plain MLP and two TabM models with an :class:`~kleros.layers.IndependentNormal`
head on each member learn a target whose training data has a gap.
:class:`~kleros.layers.EnsembleAverageDistribution` turns the members into the
prediction of the ensemble. The second TabM is trained the wrong way, on the loss of the
averaged prediction, to show why each member must be trained on its own loss.
"""

# %%
# The data
# --------
# Three features; the target is a sine of ``x0`` plus ``0.5 x1``, with noise that grows with
# ``|x0|``. The training rows have no ``x0`` in ``(-1, 1)``: the gap rows test the model
# where it has seen no data.
import copy
import math
import warnings

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros


def mean_function(x: torch.Tensor) -> torch.Tensor:
    """The noise-free target."""
    return torch.sin(2 * x[:, 0]) + 0.5 * x[:, 1]


def noise_scale(x: torch.Tensor) -> torch.Tensor:
    """The standard deviation of the noise."""
    return 0.1 + 0.1 * x[:, 0].abs()


def make_data(
    n: int, generator: torch.Generator, gap: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 3, generator=generator)
    if gap:  # x0 inside the gap only
        x[:, 0] = 2 * torch.rand(n, generator=generator) - 1
    else:  # x0 in [-3, -1] or [1, 3]
        side = 2 * torch.randint(0, 2, (n,), generator=generator) - 1
        x[:, 0] = side * (1 + 2 * torch.rand(n, generator=generator))
    noise = noise_scale(x) * torch.randn(n, generator=generator)
    return x, (mean_function(x) + noise)[:, None]


generator = torch.Generator().manual_seed(0)
x_train, y_train = make_data(2000, generator)
x_val, y_val = make_data(1000, generator)
x_test, y_test = make_data(2000, generator)
x_gap, y_gap = make_data(2000, generator, gap=True)

# %%
# The models
# ----------
# TabM is ``TabMBackbone -> LinearEnsemble -> head``: the backbone gives every member its
# features, :class:`~kleros.layers.LinearEnsemble` is the output layer of each member, and
# the head is :class:`~kleros.layers.EnsembleAverageDistribution` around the head of one
# member. The params are the member's, of shape ``[B, k, 1]``, one distribution per
# member; the head's methods give their average. The width is smaller than the default
# 512 to keep this example fast.

K = 32


def make_model(kind: str) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(0)
    member = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
    if kind == "MLP":
        proj = nn.Linear(128, member.input_size)
        layers = [nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()]
        return nn.Sequential(*layers, proj, member), member
    head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=K)
    backbone = kleros.layers.TabMBackbone(
        in_features=3, ensemble_size=K, num_layers=2, hidden_size=128
    )
    proj = kleros.layers.LinearEnsemble(
        in_features=128, out_features=head.input_size, ensemble_size=K
    )
    return nn.Sequential(backbone, proj, head), head


# %%
# Training: the mean of the member losses
# ---------------------------------------
# **Each member is trained on its own loss, and the loss is their mean**:
# :class:`~kleros.losses.NLLLoss` takes the member head, ``head.member``, and the target
# repeated for every member, ``head.member_target(y)`` of shape ``[B, k, 1]``, and averages
# over the rows and the members. The wrong way, ``mixture_loss=True`` below, takes the loss
# of the ensemble's prediction, ``head.nll``, the density of the average of the members:
# then the members no longer each fit the data, they make up for each other. The head
# warns about such a loss; the warning is silenced here on purpose.
#
# What is *evaluated* is the ensemble: the validation NLL of the average distribution
# :math:`\frac1k \sum_i p_i(y \mid x)`, ``head.nll``, picks the weights to keep (early
# stopping).


def train(kind: str, mixture_loss: bool = False):
    model, head = make_model(kind)
    ensemble = isinstance(head, kleros.layers.EnsembleAverageDistribution)
    loss_fn = kleros.losses.NLLLoss(head.member if ensemble else head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    batches = torch.Generator().manual_seed(0)
    best_nll, best_state = math.inf, None
    for step in range(3000):
        model.train()
        rows = torch.randint(0, len(x_train), (256,), generator=batches)
        x, y = x_train[rows], y_train[rows]
        if mixture_loss:  # WRONG: the loss of the averaged prediction
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loss = head.nll(model(x), y).mean()
        elif ensemble:  # right: the mean of the member losses
            loss = loss_fn(model(x), head.member_target(y))
        else:
            loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 99:  # early stopping on the ensemble
            model.eval()
            with torch.no_grad():
                nll = head.nll(model(x_val), y_val).mean().item()
            if nll < best_nll:
                best_nll, best_state = nll, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), head


models = {
    "MLP": train("MLP"),
    "TabM": train("TabM"),
    "TabM, loss of the mixture": train("TabM", mixture_loss=True),
}

# %%
# The ensemble's prediction
# -------------------------
# The head and the exported model give the average distribution of the members. Its mean
# is the mean of the member means, and its variance is the mean of the member variances
# (``noise_stddev``) plus the variance of the member means (``epistemic_stddev``).


def predict(model, head, x):
    with torch.no_grad():
        params = model(x)
        mean, stddev = head.mean(params)[:, 0], head.stddev(params)[:, 0]
        if not isinstance(head, kleros.layers.EnsembleAverageDistribution):  # the MLP
            return mean, stddev, torch.zeros_like(mean), mean[:, None]
        members = head.member.mean(params)[..., 0]  # [B, k], to draw a few members
        return mean, stddev, head.epistemic_stddev(params)[:, 0], members


print(f"{'':26} {'NLL':>13} {'90% coverage':>13} {'epistemic sd':>13}")
print(f"{'model':26} {'test':>6} {'gap':>6} {'test':>6} {'gap':>6} {'test':>6} {'gap':>6}")
for name, (model, head) in models.items():
    row = []
    with torch.no_grad():
        for x, y in ((x_test, y_test), (x_gap, y_gap)):
            row.append(head.nll(model(x), y).mean().item())
    for x, y in ((x_test, y_test), (x_gap, y_gap)):
        mean, stddev, _, _ = predict(model, head, x)
        row.append(((y[:, 0] - mean).abs() < 1.645 * stddev).float().mean().item())
    row += [predict(model, head, x)[2].mean().item() for x in (x_test, x_gap)]
    print(f"{name:26} " + " ".join(f"{v:6.3f}" for v in row))

# %%
# On the test rows the three models are close. In the gap, the MLP drifts from the true
# mean while its intervals stay as narrow as on its training data: they cover about 60% of
# the rows. TabM stays close to the truth there, and its members disagree more than twice
# as much in the gap as on the test rows; beyond the training range (``|x0| > 3``, the thin
# lines are 8 members) they fan out and the interval widens. Trained on the loss of the
# mixture, TabM's members disagree *more* on the test rows than in the gap: their spread no
# longer measures what the model does not know, and the coverage drops.

grid = torch.linspace(-4, 4, 400)
x_grid = torch.zeros(len(grid), 3)
x_grid[:, 0] = grid
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, (name, (model, head)) in zip(axes, models.items(), strict=False):
    mean, stddev, epistemic, members = predict(model, head, x_grid)
    ax.axvspan(-1, 1, color="0.92", label="no training data")
    if members.shape[1] > 1:
        ax.plot(grid, members[:, :8], color="C1", lw=0.6, alpha=0.6)
    ax.fill_between(
        grid, mean - 1.645 * stddev, mean + 1.645 * stddev, alpha=0.3, label="90% interval"
    )
    ax.plot(grid, mean_function(x_grid), "k--", lw=1, label="true mean")
    ax.plot(grid, mean, color="C0", lw=1.5, label="predicted mean")
    ax.set_title(name)
    ax.set_xlabel("x0")
    ax.set_ylim(-3, 3)
axes[0].legend(loc="lower left", fontsize=7)

# %%
# Fewer members for serving
# -------------------------
# Serving cost grows with ``k``. After training, :func:`~kleros.layers.select_members_`
# keeps a subset of the members, in the backbone and the output layer at once. The members
# are chosen on the validation rows, greedily: each step adds the member that lowers the
# ensemble's NLL the most, computed here from the log densities of the members. Calling
# it is optional: a model that is not pruned serves the full ensemble. It also sets the
# ``ensemble_size`` of the head.


def member_log_prob(model, head, x, y):
    """Log density of ``y`` under each member, ``[B, k]``."""
    return head.member.log_prob(model(x), head.member_target(y))[..., 0]


def mixture_nll(log_prob: torch.Tensor) -> torch.Tensor:
    """NLL of the average of the members whose log densities are given."""
    return -(log_prob.logsumexp(1) - math.log(log_prob.shape[1])).mean()


model, head = models["TabM"]
with torch.no_grad():
    log_prob_val = member_log_prob(model, head, x_val, y_val)
    log_prob_test = member_log_prob(model, head, x_test, y_test)
chosen: list[int] = []
greedy_test = []
for _ in range(K):
    rest = [i for i in range(K) if i not in chosen]
    best = min(rest, key=lambda i: mixture_nll(log_prob_val[:, chosen + [i]]).item())
    chosen.append(best)
    greedy_test.append(mixture_nll(log_prob_test[:, chosen]).item())
order = torch.randperm(K, generator=torch.Generator().manual_seed(0)).tolist()
random_test = [mixture_nll(log_prob_test[:, order[:m]]).item() for m in range(1, K + 1)]

kleros.layers.select_members_(model, chosen[:8])
with torch.no_grad():
    print(f"{head.ensemble_size} members: test NLL {head.nll(model(x_test), y_test).mean():.3f}")

sizes = range(1, K + 1)
axes[3].plot(sizes, greedy_test, label="greedy on validation")
axes[3].plot(sizes, random_test, label="random order")
axes[3].set_xlabel("members kept")
axes[3].set_ylabel("test NLL of the ensemble")
axes[3].set_title("select_members_")
axes[3].legend(fontsize=7)
fig.tight_layout()
plt.show()
