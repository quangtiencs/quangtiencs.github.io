"""
Outliers: normal, Student's t and Laplace heads
===============================================

Five percent of the training targets are gross outliers. A normal head explains them by
inflating its scale everywhere, so its intervals become far too wide for the clean data and
its median is pulled towards the outliers. A Laplace head, with exponential tails, keeps an
accurate median but still widens its intervals. A Student's t head with ``df=3`` has
polynomial tails: it treats the outliers as rare events and keeps tight intervals with close
to nominal coverage.
"""

# %%
# Data: a smooth signal with light noise, plus rare wild errors in training
# -------------------------------------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int, outlier_rate: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 6 - 3
    y = torch.sin(x) + 0.2 * torch.randn(n, 1)
    outlier = torch.rand(n, 1) < outlier_rate
    return x, torch.where(outlier, y + 6 * torch.randn(n, 1), y)


x_train, y_train = make_data(2000, outlier_rate=0.05)
x_test, y_test = make_data(2000, outlier_rate=0.0)  # the clean signal we want to describe


# %%
# Fit three heads with the same network and the same loss
# -------------------------------------------------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    model = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(1500):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Normal": kleros.layers.IndependentNormal(event_shape=1),
    "Student's t (df=3)": kleros.layers.IndependentStudentT(event_shape=1, df=3.0),
    "Laplace": kleros.layers.IndependentLaplace(event_shape=1),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Compare on clean test data
# --------------------------
# The coverage of the central 80 % interval should be close to 0.8 on the clean data
# (:func:`kleros.metrics.coverage`); the interval score charges its width and its misses
# together (:func:`kleros.metrics.interval_score`, lower is better).
print(f"{'head':20} {'median error':>12} {'80% coverage':>13} {'width':>7} {'score':>7}")
with torch.no_grad():
    for name, model in models.items():
        head = heads[name]
        params = model(x_test)
        q = head.quantiles(params, (0.1, 0.5, 0.9))
        error = (q[..., 1] - torch.sin(x_test)).abs().mean()
        covered = kleros.metrics.coverage(head, params, y_test, levels=(0.8,)).float().mean()
        width = (q[..., 2] - q[..., 0]).mean()
        score = kleros.metrics.interval_score(head, params, y_test, level=0.8).mean()
        print(f"{name:20} {error:12.3f} {covered:13.3f} {width:7.3f} {score:7.3f}")

# %%
# Plot the median and the 80 % interval of each head
# --------------------------------------------------
grid = torch.linspace(-3, 3, 200)[:, None]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        q = heads[name].quantiles(model(grid), (0.1, 0.5, 0.9))[:, 0]
        ax.scatter(x_train, y_train, s=2, color="0.6", label="training data")
        ax.fill_between(grid[:, 0], q[:, 0], q[:, 2], alpha=0.3, label="80 % interval")
        ax.plot(grid[:, 0], q[:, 1], label="median")
        ax.set_title(name)
        ax.set_ylim(-3, 3)
        ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
plt.show()
