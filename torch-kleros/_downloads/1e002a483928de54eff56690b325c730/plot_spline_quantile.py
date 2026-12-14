"""
A shape outside every family: the spline quantile head
======================================================

The target has two modes whose distance changes with the input, and the lower mode holds
30 % of the probability. No family with one mode can follow it: a normal head and a
Johnson SU head put their median between the modes, where there is no data. The spline
quantile head predicts the quantiles themselves, at fixed levels, and joins them with
straight lines, so it assumes no family. It is trained with the continuous ranked
probability score (CRPS) instead of the likelihood. A mixture of normals, which contains
the true distribution here, is the reference.
"""

# %%
# Data with two modes
# -------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
WEIGHT, NOISE = 0.3, 0.25


def modes(x: torch.Tensor) -> torch.Tensor:
    return 1 + 0.5 * torch.sin(2 * x)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 4 - 2
    sign = torch.where(torch.rand(n, 1) < WEIGHT, -1.0, 1.0)
    return x, sign * modes(x) + NOISE * torch.randn(n, 1)


def true_quantiles(x: torch.Tensor, levels: tuple[float, ...]) -> torch.Tensor:
    """Quantiles of the two-mode mixture, by bisection on its cdf."""
    m, q = modes(x).double(), torch.tensor(levels, dtype=torch.float64)
    lo, hi = torch.full((len(x), len(levels)), -6.0), torch.full((len(x), len(levels)), 6.0)
    lo, hi = lo.double(), hi.double()
    for _ in range(60):
        mid = (lo + hi) / 2
        lower = torch.special.ndtr((mid + m) / NOISE)
        cdf = WEIGHT * lower + (1 - WEIGHT) * torch.special.ndtr((mid - m) / NOISE)
        lo, hi = torch.where(cdf < q, mid, lo), torch.where(cdf < q, hi, mid)
    return ((lo + hi) / 2).float()


x_train, y_train = make_data(4000)
x_test, y_test = make_data(8000)

# %%
# Fit four heads with the same network
# ------------------------------------
# Only the loss differs: :class:`~kleros.losses.CRPSLoss` for the spline quantile head,
# :class:`~kleros.losses.NLLLoss` for the families. ``NLLLoss`` refuses the spline
# quantile head, whose density is a step function that maximum likelihood cannot fit.
heads = {
    "Normal": kleros.layers.IndependentNormal(event_shape=1),
    "Johnson SU": kleros.layers.IndependentJohnsonSU(event_shape=1),
    "Mixture of 3 normals": kleros.layers.IndependentMixtureNormal(event_shape=1, num_components=3),
    "Spline quantile": kleros.layers.IndependentSplineQuantile(event_shape=1),
}


def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    torch.manual_seed(0)
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), proj, head)
    loss_fn = (
        kleros.losses.CRPSLoss(head)
        if isinstance(head, kleros.layers.IndependentSplineQuantile)
        else kleros.losses.NLLLoss(head)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(2000):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


models = {name: fit(head) for name, head in heads.items()}

# %%
# Compare the quantiles with the true ones
# ----------------------------------------
# The true conditional quantiles are known here, so each head is judged by the error of
# its quantiles at nine levels, in units of the true interquartile range, and by the
# share of test targets inside its 90 % interval. The CRPS of a head without a closed
# form is twice the mean pinball loss over a fine grid of levels.
LEVELS = (0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95)
GRID = tuple((i + 0.5) / 100 for i in range(100))

truth = true_quantiles(x_test, LEVELS)
iqr = (truth[:, 6] - truth[:, 2]).mean()
print(f"{'head':22} {'raw size':>8} {'quantile error':>15} {'in 90 %':>8} {'test CRPS':>10}")
with torch.no_grad():
    for name, model in models.items():
        head = heads[name]
        params = model(x_test)
        q = head.quantiles(params, LEVELS)[:, 0]
        error = (q - truth).abs().mean() / iqr
        inside = ((y_test[:, 0] >= q[:, 0]) & (y_test[:, 0] <= q[:, -1])).float().mean()
        fine = head.quantiles(params, GRID)[:, 0]
        diff = y_test - fine
        pinball = diff * (torch.tensor(GRID) - (diff < 0).float())
        crps = 2 * pinball.mean()
        print(f"{name:22} {head.input_size:8d} {error:15.3f} {inside:8.3f} {crps:10.4f}")
    spline = heads["Spline quantile"]
    exact = spline.crps(models["Spline quantile"](x_test), y_test).mean()
    print(f"closed-form CRPS of the spline quantile head: {exact:.4f}")

# %%
# Plot the quantiles of each head
# -------------------------------
# The dashed lines are the true 5 %, 25 %, 50 %, 75 % and 95 % quantiles. The lower mode
# holds 30 % of the probability, so the 25 % quantile lies in it and the median in the
# upper mode, for every input. A family with one mode puts them between the two.
grid = torch.linspace(-2, 2, 200)[:, None]
shown = (0.05, 0.25, 0.5, 0.75, 0.95)
truth_grid = true_quantiles(grid, shown)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        q = heads[name].quantiles(model(grid), shown)[:, 0]
        ax.scatter(x_test[:1500], y_test[:1500], s=2, color="0.75", label="test data")
        ax.fill_between(grid[:, 0], q[:, 0], q[:, 4], alpha=0.2, color="C0", label="5 % to 95 %")
        ax.fill_between(grid[:, 0], q[:, 1], q[:, 3], alpha=0.4, color="C0", label="25 % to 75 %")
        ax.plot(grid[:, 0], q[:, 2], color="C0", label="median")
        for i in range(len(shown)):
            label = "true quantiles" if i == 0 else None
            ax.plot(grid[:, 0], truth_grid[:, i], "k--", linewidth=0.7, label=label)
        ax.set_title(name)
        ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=7)
fig.tight_layout()
plt.show()
