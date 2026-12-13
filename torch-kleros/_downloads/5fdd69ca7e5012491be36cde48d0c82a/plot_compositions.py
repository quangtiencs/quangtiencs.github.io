"""
Compositions: Dirichlet against independent beta heads
======================================================

The land of a region splits into forest, farmland and urban area: three positive shares
that sum to 1. Independent beta heads, one per share, can describe each share on its own,
but their samples do not sum to 1, and they miss that the shares compete: more forest
means less of the rest. Any statement about several shares at once, such as the gap
between forest and farmland, comes out wrong. :class:`kleros.layers.Dirichlet` models the
shares jointly, on the simplex.
"""

# %%
# Shares that depend on elevation
# -------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def concentration(x: torch.Tensor) -> torch.Tensor:
    logits = torch.cat([2.0 * x, -1.5 * x, -0.5 - 2.0 * x], -1)  # forest, farmland, urban
    precision = 8 + 30 * (x + 1) / 2  # compositions are more uniform at high elevation
    return torch.softmax(logits, -1) * precision


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 2 - 1
    return x, torch.distributions.Dirichlet(concentration(x)).sample()


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    model = nn.Sequential(
        nn.Linear(1, 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1000):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Independent beta": kleros.layers.IndependentBeta(event_shape=3),
    "Dirichlet": kleros.layers.Dirichlet(event_shape=3),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Marginals are fine; the composition is not
# ------------------------------------------
# Both heads cover each share with their 90 % intervals. Only the Dirichlet samples sum
# to 1, and only they cover the gap between forest and farmland: the shares are
# negatively correlated, so the gap varies more than independent shares suggest.
gap = y_test[:, 0] - y_test[:, 1]
print(f"{'head':17} {'coverage':>9} {'mean |sum - 1|':>15} {'coverage of forest - farmland':>30}")
samples = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        q = head.quantiles(params, (0.05, 0.95))
        coverage = ((y_test >= q[..., 0]) & (y_test <= q[..., 1])).float().mean()
        s = head.sample(params, (400,))
        samples[name] = s
        off = (s.sum(-1) - 1).abs().mean()
        lo, hi = torch.quantile(s[..., 0] - s[..., 1], torch.tensor([0.05, 0.95]), dim=0)
        gap_coverage = ((gap >= lo) & (gap <= hi)).float().mean()
        print(f"{name:17} {coverage:9.3f} {off:15.3f} {gap_coverage:30.3f}")

# %%
# Samples for one region
# ----------------------
# Each point is one composition, shown by its forest and farmland shares; the urban share
# is the rest. Compositions lie below the diagonal, where the shares sum to at most 1.
point = torch.tensor([[0.2]])
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharex=True, sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        s = heads[name].sample(model(point), (1000,))[:, 0]
        ax.scatter(s[:, 0], s[:, 1], s=4, alpha=0.4)
        ax.plot([0, 1], [1, 0], color="black", linewidth=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("forest share")
axes[0].set_ylabel("farmland share")
fig.tight_layout()
plt.show()
