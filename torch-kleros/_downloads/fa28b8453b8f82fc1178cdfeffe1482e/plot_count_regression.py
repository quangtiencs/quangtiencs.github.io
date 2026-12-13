"""
Overdispersed counts: Poisson against negative binomial
=======================================================

Daily demand varies more than a Poisson model allows: its variance is several times its
mean. A Poisson head fits the mean but its intervals are far too narrow. A negative
binomial head learns the extra variance through its ``concentration``. Both heads are
scale-only on ``rate``: ``estimate_target_stats_`` divides by the mean count, while ``y`` stays
an integer.
"""

# %%
# Counts with a variance well above the mean
# ------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2) * 2 - 1
    mean = 50 * torch.exp(x[:, :1] + 0.5 * torch.sin(3 * x[:, 1:]))
    r = 3.0  # variance = mean + mean**2 / 3
    rate = torch.distributions.Gamma(r, r / mean).sample()
    return x, torch.poisson(rate)


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(800):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Poisson": kleros.layers.IndependentPoisson(event_shape=1),
    "Negative binomial": kleros.layers.IndependentNegativeBinomial(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}
print(f"target_scale = {heads['Poisson'].target_scale.item():.1f} (the mean count)")

# %%
# Test NLL and the coverage of the 80 % interval
# ----------------------------------------------
print(f"{'head':18} {'test NLL':>9} {'in [p10, p90]':>14}")
intervals = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        q = head.quantiles(params, (0.1, 0.9))
        intervals[name] = q[:, 0]
        covered = ((y_test >= q[..., 0]) & (y_test <= q[..., 1])).float().mean()
        print(f"{name:18} {nll:9.3f} {covered:14.3f}")

# %%
# Intervals along the first input
# -------------------------------
order = torch.argsort(x_test[:300, 0])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (name, q) in zip(axes, intervals.items(), strict=True):
    xs = x_test[:300, 0][order]
    ax.scatter(xs, y_test[:300, 0][order], s=4, color="0.5", label="test counts")
    ax.vlines(xs, q[:300, 0][order], q[:300, 1][order], alpha=0.3, label="80 % interval")
    ax.set_title(name)
    ax.set_xlabel("first input")
axes[0].set_ylabel("count")
axes[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
