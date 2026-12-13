"""
Skewed noise: normal, asymmetric Laplace and Johnson SU heads
=============================================================

The noise is right-skewed: small errors below the signal, occasional large ones above it.
A normal head is symmetric, so it puts too much mass below and too little in the long upper
tail. The asymmetric Laplace head learns different decay rates on each side; the Johnson
SU head learns skewness and tail weight separately. Both follow the two tails.
"""

# %%
# Data with right-skewed, heteroscedastic noise
# ---------------------------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 4 - 2
    sigma = 0.3 + 0.2 * x**2
    noise = torch.exp(0.8 * torch.randn(n, 1)) - math.exp(0.32)  # mean 0, long upper tail
    return x, torch.sin(1.5 * x) + sigma * noise


x_train, y_train = make_data(4000)
x_test, y_test = make_data(4000)


# %%
# Fit three heads with the same network
# -------------------------------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    model = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(1500):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Normal": kleros.layers.IndependentNormal(event_shape=1),
    "Asymmetric Laplace": kleros.layers.IndependentAsymmetricLaplace(event_shape=1),
    "Johnson SU": kleros.layers.IndependentJohnsonSU(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Compare the tails on test data
# ------------------------------
# A calibrated head puts 5 % of the test targets below its 5 % quantile and 5 % above its
# 95 % quantile.
print(f"{'head':20} {'test NLL':>9} {'below p5':>9} {'above p95':>10}")
with torch.no_grad():
    for name, model in models.items():
        head = heads[name]
        params = model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        q = head.quantiles(params, (0.05, 0.95))
        below = (y_test < q[..., 0]).float().mean()
        above = (y_test > q[..., 1]).float().mean()
        print(f"{name:20} {nll:9.3f} {below:9.3f} {above:10.3f}")

# %%
# Plot the median and the 90 % interval of each head
# --------------------------------------------------
grid = torch.linspace(-2, 2, 200)[:, None]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        q = heads[name].quantiles(model(grid), (0.05, 0.5, 0.95))[:, 0]
        ax.scatter(x_test[:1500], y_test[:1500], s=2, color="0.6", label="test data")
        ax.fill_between(grid[:, 0], q[:, 0], q[:, 2], alpha=0.3, label="90 % interval")
        ax.plot(grid[:, 0], q[:, 1], label="median")
        ax.set_title(name)
        ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="upper center", fontsize=8)
fig.tight_layout()
plt.show()
