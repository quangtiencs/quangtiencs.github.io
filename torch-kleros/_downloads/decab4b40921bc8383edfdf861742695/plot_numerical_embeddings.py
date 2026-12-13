"""
Numerical embeddings for tabular regression
===========================================

An MLP that takes numerical features as plain scalars fits smooth functions of them well,
and fits poorly what changes quickly or abruptly with one feature: a periodic pattern, a
threshold. Numerical embeddings map each feature to a vector before the MLP mixes them,
which makes such functions easy to learn.

Below, the same MLP with a :class:`~kleros.layers.IndependentNormal` head trains on a
tabular task four times: on the plain features, and behind
:class:`~kleros.layers.LinearReLUEmbeddings`, :class:`~kleros.layers.PeriodicEmbeddings`
and :class:`~kleros.layers.PiecewiseLinearEmbeddings`. Each run keeps the weights of its
best validation NLL (early stopping), so that none is penalised for overfitting first.
"""

# %%
# The data
# --------
# Four features in ``[0, 1]``. The target is a fast sine of ``x1``, a step in ``x2``,
# a square root of the skewed ``x0`` (most of its values lie near 0), and noise whose
# scale grows with ``x1``. ``x3`` is irrelevant.
import copy
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros


def mean_function(x: torch.Tensor) -> torch.Tensor:
    """The noise-free target."""
    return torch.sin(8 * math.pi * x[:, 1]) + 2.0 * (x[:, 2] > 0.6) + 3 * x[:, 0].sqrt()


def noise_scale(x: torch.Tensor) -> torch.Tensor:
    """The standard deviation of the noise."""
    return 0.1 + 0.4 * x[:, 1]


def make_data(n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 4, generator=generator)
    x[:, 0] = x[:, 0] ** 3
    noise = noise_scale(x) * torch.randn(n, generator=generator)
    return x, (mean_function(x) + noise)[:, None]


generator = torch.Generator().manual_seed(0)
x_train, y_train = make_data(3000, generator)
x_val, y_val = make_data(1000, generator)
x_test, y_test = make_data(3000, generator)

# Standardise the inputs, as for any MLP; the bins of the piecewise-linear embeddings are
# estimated on the same standardised training features.
x_loc, x_scale = x_train.mean(0), x_train.std(0)


def standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x_loc) / x_scale


# %%
# Four models
# -----------
# Every model is ``embeddings -> Flatten -> MLP -> proj -> head``; only the embeddings
# differ. Their arguments are the defaults; ``PiecewiseLinearEmbeddings`` needs its bins
# from the training features first.


def make_model(kind: str) -> tuple[nn.Module, kleros.layers.IndependentNormal]:
    torch.manual_seed(0)
    num_features = x_train.shape[1]
    if kind == "MLP":
        embeddings = nn.Identity()
        width = num_features
    elif kind == "LinearReLU":
        embeddings = kleros.layers.LinearReLUEmbeddings(num_features=num_features)
        width = embeddings.output_shape.numel()
    elif kind == "Periodic":
        embeddings = kleros.layers.PeriodicEmbeddings(num_features=num_features, lite=True)
        width = embeddings.output_shape.numel()
    else:
        embeddings = kleros.layers.PiecewiseLinearEmbeddings(
            num_features=num_features, embedding_dim=12
        )
        embeddings.estimate_bins_(standardise(x_train))
        width = embeddings.output_shape.numel()
    head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
    proj = nn.Linear(128, head.input_size)
    model = nn.Sequential(
        embeddings,
        nn.Flatten(),
        nn.Linear(width, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        proj,
        head,
    )
    return model, head


def train(kind: str) -> tuple[nn.Module, kleros.layers.IndependentNormal]:
    model, head = make_model(kind)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    batches = torch.Generator().manual_seed(0)
    best_nll, best_state = math.inf, None
    for step in range(4000):
        model.train()
        rows = torch.randint(0, len(x_train), (256,), generator=batches)
        optimizer.zero_grad()
        loss_fn(model(standardise(x_train[rows])), y_train[rows]).backward()
        optimizer.step()
        if step % 100 == 99:  # early stopping on the validation NLL
            model.eval()
            with torch.no_grad():
                nll = -head.log_prob(model(standardise(x_val)), y_val).mean().item()
            if nll < best_nll:
                best_nll, best_state = nll, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), head


kinds = ["MLP", "LinearReLU", "Periodic", "PiecewiseLinear"]
models = {kind: train(kind) for kind in kinds}

# %%
# Test scores
# -----------
# The oracle knows the mean and the noise: its NLL is
# :math:`\mathbb E[\log \sigma(x)] + \frac12 \log(2\pi e) \approx 0.13` and its RMSE
# :math:`\sqrt{\mathbb E[\sigma(x)^2]} \approx 0.32`.

print(f"{'model':16} {'test NLL':>9} {'RMSE':>6}")
for kind, (model, head) in models.items():
    with torch.no_grad():
        params = model(standardise(x_test))
    nll = -head.log_prob(params, y_test).mean().item()
    rmse = (head.mean(params) - y_test).pow(2).mean().sqrt().item()
    print(f"{kind:16} {nll:9.3f} {rmse:6.3f}")

# %%
# The fit along ``x1``
# --------------------
# With the other features at their median, the plain MLP cuts the troughs of the sine
# and drifts away at the edge, ``x1 = 1``. Every embedding follows the sine, and its
# interval widens with ``x1`` as the noise does.

grid = torch.linspace(0, 1, 400)
x_grid = x_train.median(0).values.repeat(len(grid), 1)
x_grid[:, 1] = grid
truth = mean_function(x_grid)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
for ax, (kind, (model, head)) in zip(axes, models.items(), strict=True):
    with torch.no_grad():
        params = model(standardise(x_grid))
        mean = head.mean(params)[:, 0]
        band = head.quantiles(params, (0.05, 0.95))[:, 0]
    ax.fill_between(grid, band[:, 0], band[:, 1], alpha=0.3, label="90% interval")
    ax.plot(grid, truth, "k--", lw=1, label="true mean")
    ax.plot(grid, mean, lw=1.5, label="predicted mean")
    ax.set_title(kind)
    ax.set_xlabel("x1")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
plt.show()
