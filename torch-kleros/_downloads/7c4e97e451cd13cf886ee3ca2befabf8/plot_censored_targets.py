"""
Clipped readings: normal, truncated and censored heads
======================================================

A sensor saturates: it reports ``clip(y, 0, 10)``. Readings at 0 or 10 mean "at or beyond
the bound". A normal head treats them as exact values and bends its estimate of the signal
towards the bounds. A truncated head is no fix: it assumes values never reach the bounds,
so it can only explain piles of readings at a bound by moving the parent ``loc`` far
outside. The censored (Tobit) head models the clipping itself and recovers the latent
signal.
"""

# %%
# A latent signal, observed through a saturating sensor
# -----------------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
LOW, HIGH = 0.0, 10.0


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 4 - 2
    signal = 5 + 6 * torch.sin(1.5 * x)
    latent = signal + 1.5 * torch.randn(n, 1)
    return x, latent.clamp(LOW, HIGH), signal


x_train, y_train, _ = make_data(4000)
x_test, y_test, signal_test = make_data(4000)
print(f"share of clipped readings: {((y_train == LOW) | (y_train == HIGH)).float().mean():.2f}")


# %%
# Fit three heads to the clipped readings
# ---------------------------------------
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
    "Truncated normal": kleros.layers.IndependentTruncatedNormal(event_shape=1, low=LOW, high=HIGH),
    "Censored normal": kleros.layers.IndependentCensoredNormal(event_shape=1, low=LOW, high=HIGH),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# How well does ``loc`` recover the latent signal?
# ------------------------------------------------
# Near the bounds, where readings saturate, only the censored head stays unbiased. The
# truncated head's ``loc`` is not an estimate of the signal at all.
print(f"{'head':18} {'|loc - signal|':>15} {'near the bounds':>16}")
near = (signal_test < 1.5) | (signal_test > 8.5)
with torch.no_grad():
    for name, model in models.items():
        error = (model(x_test)["loc"] - signal_test).abs()
        print(f"{name:18} {error.mean():15.3f} {error[near].mean():16.3f}")

# %%
# Plot the estimated signal of each head
# --------------------------------------
grid = torch.linspace(-2, 2, 200)[:, None]
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(x_test[:1500], y_test[:1500], s=2, color="0.6", label="clipped readings")
ax.plot(grid[:, 0], 5 + 6 * torch.sin(1.5 * grid[:, 0]), color="black", label="latent signal")
with torch.no_grad():
    for name in ("Normal", "Censored normal"):  # the truncated loc lies far off the plot
        ax.plot(grid[:, 0], models[name](grid)["loc"][:, 0], label=f"loc, {name.lower()}")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
