"""
Wind direction: normal against von Mises
========================================

Wind direction is an angle: a direction of 179 degrees is close to one of -179 degrees.
A normal head on the raw angle treats them as far apart, so where the wind blows from
around the cut at 180 degrees it predicts a mean in the opposite direction and an
interval that covers almost the whole circle.
:class:`kleros.layers.IndependentVonMises` is the circular analogue of the normal: it
wraps around, and its intervals are centred on the mean direction.
"""

# %%
# Directions that cross the cut
# -----------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 2 - 1  # a pressure gradient, scaled
    mean = 2.0 + 1.5 * x  # from 0.5 to 3.5 radians: crosses the cut at pi
    kappa = 4 + 12 * (x + 1) / 2
    y = torch.distributions.VonMises(mean, kappa).sample()
    return x, torch.remainder(y + math.pi, 2 * math.pi) - math.pi  # in [-pi, pi)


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
    "Normal on the angle": kleros.layers.IndependentNormal(event_shape=1),
    "Von Mises": kleros.layers.IndependentVonMises(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}


# %%
# Error of the mean direction and coverage of the 90 % interval
# -------------------------------------------------------------
# Both are measured on the circle: the angular error is the shortest arc, and a direction
# is covered when it lies in the arc between the two quantiles.
def arc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (torch.remainder(a - b + math.pi, 2 * math.pi) - math.pi).abs()


print(f"{'head':20} {'mean angular error':>19} {'90% coverage':>13} {'mean width':>11}")
means = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        mean = head.mean(params)
        means[name] = mean[:, 0]
        q = head.quantiles(params, (0.05, 0.95))[:, 0]
        width = (q[:, 1] - q[:, 0]).clamp(max=2 * math.pi)
        inside = arc(y_test[:, 0], q[:, 0]) + arc(q[:, 1], y_test[:, 0])
        covered = (inside <= width + 1e-6).float().mean()
        error = arc(mean[:, 0], y_test[:, 0]).mean()
        print(f"{name:20} {error:19.3f} {covered:13.3f} {width.mean():11.3f}")

# %%
# Predicted mean direction
# ------------------------
order = x_test[:, 0].argsort()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(x_test[:, 0], y_test[:, 0], s=2, alpha=0.2, color="gray", label="observed")
for name, mean in means.items():
    ax.plot(x_test[order, 0], mean[order], ".", markersize=2, label=name)
ax.axhline(math.pi, color="black", linewidth=0.5)
ax.axhline(-math.pi, color="black", linewidth=0.5)
ax.set_xlabel("input x")
ax.set_ylabel("direction (radians)")
ax.legend(fontsize=8, markerscale=4)
fig.tight_layout()
plt.show()
