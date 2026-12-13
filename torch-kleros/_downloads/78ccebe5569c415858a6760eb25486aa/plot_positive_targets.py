"""
Positive targets: log-normal, gamma and Weibull heads
=====================================================

Insurance-like amounts: positive, right-skewed, in the thousands, with a spread that grows
with the level. Three heads for positive targets compete. The gamma and Weibull heads are
scale-only: ``estimate_target_stats_`` divides by the mean amount and never shifts ``y``, so the
network works with numbers of order one while ``y`` stays positive.
"""

# %%
# Gamma-distributed amounts whose shape and level depend on the inputs
# --------------------------------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2) * 2 - 1
    shape = torch.exp(0.8 + 0.7 * x[:, :1])  # from about 1 to 4.5
    mean = 2000 * torch.exp(0.6 * x[:, 1:] + 0.3 * torch.sin(3 * x[:, :1]))
    return x, torch.distributions.Gamma(shape, shape / mean).sample()


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)


# %%
# Fit three heads
# ---------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(1200):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Log-normal": kleros.layers.IndependentLogNormal(event_shape=1),
    "Gamma": kleros.layers.IndependentGamma(event_shape=1),
    "Weibull": kleros.layers.IndependentWeibull(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}
print(f"gamma target_scale = {heads['Gamma'].target_scale.item():.0f} (the mean amount)")

# %%
# Test NLL and calibration
# ------------------------
# The probability integral transform ``cdf(y)`` of a calibrated head is uniform on test
# data. The table reports the test NLL and the share of test targets in each tail decile.
print(f"{'head':12} {'test NLL':>9} {'below p10':>10} {'above p90':>10}")
pits = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        pits[name] = head.cdf(params, y_test)[:, 0]
        below = (pits[name] < 0.1).float().mean()
        above = (pits[name] > 0.9).float().mean()
        print(f"{name:12} {nll:9.3f} {below:10.3f} {above:10.3f}")

# %%
# PIT histograms
# --------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, (name, pit) in zip(axes, pits.items(), strict=True):
    ax.hist(pit.numpy(), bins=20, range=(0, 1), density=True)
    ax.axhline(1.0, color="0.4", linestyle="--")
    ax.set_title(name)
    ax.set_xlabel("cdf(y) on test data")
axes[0].set_ylabel("density")
fig.tight_layout()
plt.show()
