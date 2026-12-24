"""
Heavy tails: quantile edges and Pareto tails for a histogram head
=================================================================

The noise is Student's t with 2 degrees of freedom: its variance is infinite, and a few
targets lie hundreds of noise scales from the signal. A histogram head with equal bins
cannot serve such targets well. With ``bounds="auto"`` the bins span the most extreme
training targets, so almost all of them fall in a few bins. With ``robust=True`` the bins
are narrow, but the rare test targets beyond the bounds get zero density. Building the
head with ``spacing="quantile", tails="gpd"`` puts the inner edges at quantiles of the
training targets, where the data are, and replaces the outer two bins with generalised
Pareto tails fitted to the training targets beyond them, so every target has a density.
The spline quantile head, which assumes no family either and is trained with the CRPS,
is the reference: on this task the two score about the same, and its tails are the
more accurate.
"""

# %%
# Data with infinite variance
# ---------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

NOISE = 0.3


def make_data(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1, generator=g) * 4 - 2
    z = torch.randn(n, 1, generator=g)
    chi2 = torch.randn(n, 1, 2, generator=g).pow(2).sum(-1)
    return x, torch.sin(3 * x) + NOISE * z / torch.sqrt(chi2 / 2)


g = torch.Generator().manual_seed(0)
x_train, y_train = make_data(8000, g)
x_test, y_test = make_data(8000, g)
print(f"training targets from {y_train.min():.1f} to {y_train.max():.1f}")


# %%
# Four heads, one network
# -----------------------
# The three histogram heads take their edges from the training targets; the spline
# quantile head is trained with the CRPS, as its likelihood is not its loss.
def histograms() -> dict[str, kleros.layers.DistributionHead]:
    equal = kleros.layers.IndependentHistogram(bounds="auto", event_shape=1)
    equal.estimate_target_stats_(y_train)
    robust = kleros.layers.IndependentHistogram(bounds="auto", event_shape=1)
    robust.estimate_target_stats_(y_train, robust=True)
    tails = kleros.layers.IndependentHistogram(
        bounds="auto", event_shape=1, spacing="quantile", tails="gpd"
    )
    tails.estimate_target_stats_(y_train)
    spline = kleros.layers.IndependentSplineQuantile(event_shape=1)
    spline.estimate_target_stats_(y_train)
    return {
        "equal bins": equal,
        "equal bins, robust=True": robust,
        "quantile edges, GPD tails": tails,
        "spline quantile": spline,
    }


def fit(head: kleros.layers.DistributionHead, steps: int = 3000) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, head.input_size)
    )
    model.append(head)
    crps = isinstance(head, kleros.layers.IndependentSplineQuantile)
    loss_fn = kleros.losses.CRPSLoss(head) if crps else kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = torch.Generator().manual_seed(1)
    for _ in range(steps):
        i = torch.randint(len(x_train), (256,), generator=batches)
        optimizer.zero_grad()
        loss_fn(model(x_train[i]), y_train[i]).backward()
        optimizer.step()
    return model.eval()


heads = histograms()
models = {name: fit(head) for name, head in heads.items()}
tails = heads["quantile edges, GPD tails"]
print(f"fitted tail shapes {tails.tail_shape[0].tolist()}, the true one is 0.5")

# %%
# Scores on the test set
# ----------------------
# The test NLL counts every target; a target with zero density makes it infinite, so the
# table also gives the share of such targets and the NLL of the others. The CRPS is
# finite for every head. Above the 99 % quantile and below the 1 % quantile, 1 % of the
# targets should lie.
#
# Equal bins over the full range give the worst CRPS, and their 1 % tails are far too
# wide. The robust bounds give the robust head a low NLL on the targets inside them, but
# some test targets lie outside, with zero density. The quantile edges with GPD tails
# give every target a density and tie the robust bounds in CRPS; their tails, like those
# of the robust bounds, hold more than 1 % of the targets. The spline quantile head
# scores about the same as the GPD tails: the gaps in NLL and CRPS are within the noise
# between seeds, and other seeds reverse the order of the NLL. Its tails are the most
# accurate.
print(
    f"{'head':28} {'zero density':>12} {'NLL':>7} {'NLL rest':>8} {'CRPS':>7}"
    f" {'< q01':>6} {'> q99':>6}"
)
scores = {}
with torch.no_grad():
    for name, head in heads.items():
        p = models[name](x_test)
        log_p = head.log_prob(p, y_test)
        finite = torch.isfinite(log_p)
        q = head.quantiles(p, (0.01, 0.99))
        below = (y_test < q[..., 0]).float().mean()
        above = (y_test > q[..., 1]).float().mean()
        scores[name] = (-log_p.mean(), head.crps(p, y_test).mean())
        print(
            f"{name:28} {1 - finite.float().mean():12.2%} {-log_p.mean():7.3f}"
            f" {-log_p[finite].mean():8.3f} {scores[name][1]:7.4f} {below:6.2%} {above:6.2%}"
        )

# %%
# The predicted density at one input
# ----------------------------------
# On a log scale, at ``x = 0.5``: equal bins over the full range are too coarse to follow
# the peak. The robust bounds end the support, and training piles the clamped targets
# into the outer bins, the spikes at the bounds. The Pareto tails follow the polynomial
# decay of the true density on the right; on the left, far from the targets at this
# input, theirs falls faster, since the input sets only the mass of a tail, while its
# shape and scale are those of all the training targets beyond the edge.
x0 = torch.tensor([[0.5]])
grid = torch.linspace(-12, 12, 2401)[:, None]
loc = math.sin(1.5)
z = (grid[:, 0] - loc) / NOISE
true = torch.exp(torch.distributions.StudentT(2.0).log_prob(z)) / NOISE
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(grid[:, 0], true, color="black", lw=2, label="true")
with torch.no_grad():
    for name in ("equal bins", "equal bins, robust=True", "quantile edges, GPD tails"):
        p = models[name](x0.expand(len(grid), 1))
        axes[0].plot(grid[:, 0], heads[name].log_prob(p, grid).exp()[:, 0], label=name)
axes[0].set_yscale("log")
axes[0].set_ylim(1e-6, 3)
axes[0].set_xlabel("y")
axes[0].set_ylabel("density at x = 0.5")
axes[0].legend(fontsize=8)

# %%
# How often the test targets exceed the upper quantiles: the share above the quantile
# at level ``a`` should be ``1 - a``. Equal bins are too wide at every level. The robust
# bounds and the GPD tails put too many targets beyond their far quantiles, the GPD
# tails fewer; the spline quantile head comes closest to the nominal line.
levels = (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)
with torch.no_grad():
    for name, head in heads.items():
        q = head.quantiles(models[name](x_test), levels)
        share = (y_test[..., None] > q).float().mean((0, 1))
        axes[1].plot([1 - a for a in levels], share, marker="o", label=name)
axes[1].plot([1e-3, 0.1], [1e-3, 0.1], color="black", ls="--", label="nominal")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("1 - level")
axes[1].set_ylabel("share of test targets above the quantile")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
